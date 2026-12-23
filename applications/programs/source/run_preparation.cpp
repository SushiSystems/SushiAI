/**************************************************************************/
/* run_preparation.cpp                                                    */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file run_preparation.cpp
 * @brief Defines the build `sushiai train` runs before a run starts.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "run_preparation.hpp".
 */

#include "run_preparation.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/run_checkpoint.hpp>
#include <SushiAI/io/run_progress.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/optimizer_registry.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/optim/run_schedule.hpp>
#include <SushiAI/optim/sharpness_section.hpp>
#include <SushiAI/optim/weight_ema.hpp>
#include <SushiAI/optim/weight_ema_section.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/adapter_rules.hpp>
#include <SushiAI/train/carried_run_state.hpp>
#include <SushiAI/train/ema_slots.hpp>
#include <SushiAI/train/freeze_phases.hpp>
#include <SushiAI/train/lora_plus_assigner.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/parameter_group_registry.hpp>
#include <SushiAI/train/parameter_groups.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/train/warmup_section.hpp>
#include "quantization_setup.hpp"
#include "run_lifecycle.hpp"
#include "run_start.hpp"
#include "validation_pass.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Returns the group rules of @p spec, with the LoRA+ rule if it asks. */
            [[nodiscard]] Result<std::unique_ptr<Train::ParameterGroupAssigner>> read_group_rules(
                const Config::TrainSpec& spec)
            {
                SA_TRY_ASSIGN(std::unique_ptr<Train::ParameterGroupAssigner> rules,
                              Train::read_parameter_groups(spec.parameter_groups));
                if (spec.adapters.is_null())
                    return std::move(rules);

                SA_TRY_ASSIGN(const Train::AdapterPlan plan,
                              Train::read_adapter_plan(spec.adapters, "the adapters block"));
                if (plan.lora_plus_ratio > 1.0)
                    rules = std::make_unique<Train::LoraPlusAssigner>(std::move(rules),
                                                                      plan.lora_plus_ratio);

                return std::move(rules);
            }
        } // namespace

        RunBuild::RunBuild() = default;

        RunBuild::~RunBuild() = default;

        PreparedRun& RunBuild::prepared() noexcept
        {
            return *prepared_;
        }

        TrainingSetup& RunBuild::setup() noexcept
        {
            return *setup_;
        }

        Optim::Optimizer& RunBuild::optimizer() noexcept
        {
            return *optimizer_;
        }

        const Optim::RateSchedule* RunBuild::schedule() const noexcept
        {
            return schedule_.get();
        }

        Optim::EvaluationWeights* RunBuild::averaged_weights() noexcept
        {
            if (average_ != nullptr)
                return average_.get();

            return optimizer_->evaluation_weights();
        }

        SushiRuntime::span<const Train::FreezeRule> RunBuild::freeze_rules() const noexcept
        {
            return SushiRuntime::span<const Train::FreezeRule>(rules_.data(), rules_.size());
        }

        const std::string& RunBuild::average_description() const noexcept
        {
            return average_description_;
        }

        Status RunBuild::build_step(std::int64_t epoch)
        {
            const Config::TrainSpec& spec = *spec_;
            ExecutionBackend& backend = *backend_;

            SA_TRY_ASSIGN(setup_, TrainingSetup::make(*registries_, spec, *model_spec_, backend,
                                                      seed_, std::nullopt, scope_, epoch));
            built_epoch_ = epoch;

            SA_TRY(build_optimizer(epoch));
            SA_TRY(build_average());
            SA_TRY(bind_teacher());
            return build_lifecycle();
        }

        Status RunBuild::build_optimizer(std::int64_t epoch)
        {
            const Config::TrainSpec& spec = *spec_;
            ExecutionBackend& backend = *backend_;

            // The slots are sorted into the groups of the file before the optimizer takes them.
            SA_TRY_ASSIGN(const std::unique_ptr<Train::ParameterGroupAssigner> assigner,
                          read_group_rules(spec));
            std::vector<Optim::ParameterSlot> slots = setup_->parameters();
            const std::vector<Train::ParameterBinding>& bindings = setup_->built().parameters;
            SA_TRY_ASSIGN(std::vector<Optim::ParameterGroup> groups,
                          Train::assign_slot_groups(
                              *assigner,
                              SushiRuntime::span<const Train::ParameterBinding>(bindings.data(),
                                                                                bindings.size()),
                              SushiRuntime::span<Optim::ParameterSlot>(slots.data(),
                                                                       slots.size())));
            const auto accumulation = static_cast<std::uint64_t>(spec.grad_accum_steps);
            const std::uint64_t updates_per_epoch =
                (setup_->dataset().batch_count() + accumulation - 1) / accumulation;
            SA_TRY_ASSIGN(const std::optional<Train::WarmupOptions> warmup,
                          Train::read_warmup_section(spec.warmup));
            SA_TRY(Train::apply_warmup(warmup, updates_per_epoch, groups));
            if (spec.nominal_batch_size > 0)
            {
                const double scale = Train::nominal_decay_scale(
                    setup_->dataset().batch_size() * spec.grad_accum_steps,
                    spec.nominal_batch_size);
                for (Optim::ParameterGroup& group : groups)
                    group.decay_scale *= scale;
            }
            SA_TRY(Train::add_thaw_warmup(
                SushiRuntime::span<const Train::FreezeRule>(rules_.data(), rules_.size()), epoch,
                updates_per_epoch,
                SushiRuntime::span<Optim::ParameterSlot>(slots.data(), slots.size()), groups));
            SA_TRY_ASSIGN(optimizer_,
                          Optim::make_optimizer(backend, spec.optimizer_type, std::move(slots),
                                                spec.optimizer_attributes, "the optimizer block",
                                                std::move(groups)));

            // The scaler is attached before the state is restored, which holds its scale.
            const GraphControls& controls = setup_->controls();
            if (controls.loss_scaling())
            {
                const SushiBLAS::Tensor& scale = setup_->pool().tensor(setup_->built().loss_scale);
                SA_TRY_ASSIGN(scaler_, Optim::LossScaler::make(backend.engine(), scale,
                                                               setup_->parameters().size(),
                                                               *controls.loss_scaling()));
                SA_TRY(optimizer_->set_loss_scaler(scaler_.get()));
            }

            return Status();
        }

        Status RunBuild::build_average()
        {
            const Config::TrainSpec& spec = *spec_;
            ExecutionBackend& backend = *backend_;

            // The average is a keeper before the state starts, so a resume restores its shadows.
            keepers_.clear();
            SA_TRY_ASSIGN(const std::optional<Optim::EMAOptions> averaging,
                          Optim::read_ema_section(spec.ema));
            if (averaging)
            {
                SA_TRY_ASSIGN(std::vector<Optim::EMASlot> followed,
                              Train::bind_ema_slots(setup_->state()));
                SA_TRY_ASSIGN(average_, Optim::WeightEMA::make(backend, std::move(followed),
                                                               *averaging, scaler_.get()));
                keepers_.push_back(average_.get());
                average_description_ = Optim::describe_ema(*averaging);
            }
            else if (optimizer_->evaluation_weights() != nullptr)
            {
                average_description_ = "schedule-free";
            }

            return Status();
        }

        Status RunBuild::bind_teacher()
        {
            const Config::TrainSpec& spec = *spec_;
            ExecutionBackend& backend = *backend_;

            Train::AveragedTeacher* const averaged = setup_->averaged_teacher();
            if (averaged == nullptr)
                return Status();

            SA_FAIL_IF(average_ == nullptr, StatusCode::InvalidDescription,
                       "the averaged teacher needs the average 'ema' states");
            SA_TRY_ASSIGN(const Shape shape,
                          Train::batch_shape(setup_->given().batch,
                                             setup_->given().input_sample));
            SA_TRY_ASSIGN(Train::TracedStep traced, setup_->trace_inference(shape));
            SA_TRY_ASSIGN(student_teacher_,
                          StudentTeacher::bind(backend, std::move(traced), setup_->state(),
                                               spec.teacher->roles, *average_, *averaged));

            return Status();
        }

        Status RunBuild::build_lifecycle()
        {
            const Config::TrainSpec& spec = *spec_;

            // The lifecycle lasts over every rebuild and lists its keepers as the average does.
            if (lifecycle_ == nullptr)
            {
                SushiRuntime::span<const std::string_view> validated;
                if (spec.validation)
                {
                    const ValidationForm* const form =
                        registries_->runs.validation_of(spec.objective_type);
                    SA_FAIL_IF(form == nullptr || form->make == nullptr, StatusCode::Unsupported,
                               "the run of the objective type '{}' does not validate; remove "
                               "'validation' from the training file",
                               spec.objective_type);
                    validated = form->metric_names(setup_->objective());
                }
                SA_TRY_ASSIGN(lifecycle_, RunLifecycle::make(
                                              spec, setup_->objective().metric_names(),
                                              validated));
            }
            if (lifecycle_ != nullptr)
            {
                SA_TRY(lifecycle_->append_keepers(keepers_));
            }

            return Status();
        }

        Status RunBuild::build_run(const IO::RunProgress& start)
        {
            TrainingSetup& setup = *setup_;

            // The run is a row or the fallback run; see applications/programs/README.md.
            prepared_.emplace(PreparedRun{
                *spec_, setup.dataset(), setup.given(), setup.objective(), setup.built(),
                setup.state(), setup.pool(), *optimizer_, setup.take_updates(),
                schedule(), start, setup.controls().precision(),
            });
            prepared_->after_update = average_.get();
            prepared_->sharpness = sharpness_;
            prepared_->keepers = IO::RunStateKeepers(keepers_.data(), keepers_.size());
            prepared_->trace_size = [this, &setup](const Shape& sample)
            {
                return setup.trace_size(registries_->objectives, *spec_, *backend_, sample);
            };

            if (lifecycle_ == nullptr)
                return Status();

            if (spec_->validation)
            {
                // A schedule-free run is evaluated with its average, whatever "use_ema" says.
                Optim::EvaluationWeights* const evaluated =
                    spec_->validation->use_ema ? average_.get()
                                               : optimizer_->evaluation_weights();
                const ValidationForm* const form =
                    registries_->runs.validation_of(spec_->objective_type);
                SA_TRY_ASSIGN(validation_,
                              form->make(ValidationContext{*registries_, *spec_, *model_spec_,
                                                           *backend_, setup, evaluated}));
            }

            lifecycle_->bind(*prepared_, validation_.get());
            prepared_->lifecycle = lifecycle_.get();
            return Status();
        }

        Result<std::vector<Optim::RunStateKeeper*>> RunBuild::carried_keepers() const
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [this]()
            {
                std::vector<Optim::RunStateKeeper*> all{optimizer_.get()};
                all.insert(all.end(), keepers_.begin(), keepers_.end());
                return all;
            });
        }

        Status RunBuild::thaw(std::int64_t epoch, std::size_t step_runs)
        {
            const SushiRuntime::span<const Train::FreezeRule> rules(rules_.data(), rules_.size());
            if (Train::freeze_stage_at(rules, epoch)
                == Train::freeze_stage_at(rules, built_epoch_))
                return Status();

            IO::RunProgress start = prepared_->start;
            start.step_runs = static_cast<std::uint64_t>(step_runs);
            const StopRequest* const stop = prepared_->stop;

            SA_TRY_ASSIGN(const std::vector<Optim::RunStateKeeper*> held, carried_keepers());
            SA_TRY_ASSIGN(const Train::CarriedRunState carried,
                          Train::CarriedRunState::take(
                              setup_->state(), SushiRuntime::span<Optim::RunStateKeeper* const>(
                                                   held.data(), held.size())));

            // Everything that refers to the old step goes before the step itself.
            prepared_.reset();
            validation_.reset();
            student_teacher_.reset();
            average_.reset();
            optimizer_.reset();
            scaler_.reset();
            setup_.reset();

            SA_TRY(build_step(epoch));
            SA_TRY_ASSIGN(const std::vector<Optim::RunStateKeeper*> rebuilt, carried_keepers());
            SA_TRY(carried.restore(setup_->state(),
                                   SushiRuntime::span<Optim::RunStateKeeper* const>(
                                       rebuilt.data(), rebuilt.size())));
            SA_TRY(build_run(start));
            prepared_->stop = stop;
            return Status();
        }

        Result<std::unique_ptr<RunBuild>> prepare_run(const Registries& registries,
                                                      std::string_view origin,
                                                      const Config::TrainSpec& spec,
                                                      const Config::ModelSpec& model_spec,
                                                      ExecutionBackend& backend,
                                                      SetupScope scope)
        {
            std::unique_ptr<RunBuild> made(new RunBuild());
            made->registries_ = &registries;
            made->spec_ = &spec;
            made->model_spec_ = &model_spec;
            made->backend_ = &backend;
            made->scope_ = scope;

            SA_TRY_ASSIGN(made->seed_, Config::read_run_seed(spec, origin));
            SA_TRY_ASSIGN(made->rules_,
                          Train::read_freeze_rules(spec.freeze, "the freeze block"));
            SA_TRY_ASSIGN(made->sharpness_, Optim::read_sharpness_section(spec.sam));
            SA_TRY_ASSIGN(made->schedule_,
                          Optim::read_rate_schedule(spec.schedule, spec.optimizer_attributes));

            // A resumed checkpoint holds the optimizer state of the step that wrote it.
            std::int64_t writer = 0;
            if (!spec.resume.empty())
            {
                SA_TRY_ASSIGN(const IO::RunProgress saved, IO::read_run_progress(spec.resume));
                const auto epoch = static_cast<std::int64_t>(saved.epoch);
                writer = saved.batch > 0 || epoch == 0 ? epoch : epoch - 1;
            }
            SA_TRY(made->build_step(writer));
            SA_FAIL_IF(!spec.averaged_weights.empty() && made->averaged_weights() == nullptr,
                       StatusCode::InvalidDescription,
                       "'{}' states 'averaged_weights', which needs 'ema' or a schedule-free "
                       "optimizer to average the weights with",
                       origin);

            const IO::RunStateKeepers keepers(made->keepers_.data(), made->keepers_.size());
            IO::RunProgress start;
            SA_TRY(start_state(spec, backend, made->setup_->state(), *made->optimizer_, &start,
                               keepers));
            SA_TRY(fit_unfitted_scales(backend, spec, *made->setup_));

            // A run that does not resume averages from the weights it starts with.
            if (made->average_ != nullptr && spec.resume.empty())
            {
                SA_TRY(made->average_->restart(backend));
            }

            SA_TRY(made->build_run(start));
            return std::move(made);
        }
    } // namespace Apps
} // namespace SushiAI
