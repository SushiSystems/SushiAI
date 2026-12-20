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

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/io/run_checkpoint.hpp>
#include <SushiAI/io/run_progress.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/optimizer_registry.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/optim/run_schedule.hpp>
#include <SushiAI/optim/weight_ema.hpp>
#include <SushiAI/optim/weight_ema_section.hpp>
#include <SushiAI/train/ema_slots.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/parameter_group_registry.hpp>
#include <SushiAI/train/training_graph.hpp>
#include "run_lifecycle.hpp"
#include "run_start.hpp"
#include "validation_pass.hpp"

namespace SushiAI
{
    namespace Apps
    {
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
            return average_.get();
        }

        const std::string& RunBuild::average_description() const noexcept
        {
            return average_description_;
        }

        Result<std::unique_ptr<RunBuild>> prepare_run(const Registries& registries,
                                                      std::string_view origin,
                                                      const Config::TrainSpec& spec,
                                                      const Config::ModelSpec& model_spec,
                                                      ExecutionBackend& backend,
                                                      SetupScope scope)
        {
            std::unique_ptr<RunBuild> made(new RunBuild());

            SA_TRY_ASSIGN(const std::uint64_t seed, Config::read_run_seed(spec, origin));
            SA_TRY_ASSIGN(made->setup_, TrainingSetup::make(registries, spec, model_spec, backend,
                                                            seed, std::nullopt, scope));
            SA_TRY_ASSIGN(made->schedule_,
                          Optim::read_rate_schedule(spec.schedule, spec.optimizer_attributes));
            // The slots are sorted into the groups of the file before the optimizer takes them.
            SA_TRY_ASSIGN(const std::unique_ptr<Train::ParameterGroupAssigner> assigner,
                          Train::read_parameter_groups(spec.parameter_groups));
            std::vector<Optim::ParameterSlot> slots = made->setup_->parameters();
            const std::vector<Train::ParameterBinding>& bindings =
                made->setup_->built().parameters;
            SA_TRY_ASSIGN(std::vector<Optim::ParameterGroup> groups,
                          Train::assign_slot_groups(
                              *assigner,
                              SushiRuntime::span<const Train::ParameterBinding>(bindings.data(),
                                                                                bindings.size()),
                              SushiRuntime::span<Optim::ParameterSlot>(slots.data(),
                                                                       slots.size())));
            SA_TRY_ASSIGN(made->optimizer_,
                          Optim::make_optimizer(backend, spec.optimizer_type, std::move(slots),
                                                spec.optimizer_attributes, "the optimizer block",
                                                std::move(groups)));

            // The scaler is attached before the state is restored, which holds its scale.
            TrainingSetup& setup = *made->setup_;
            const GraphControls& controls = setup.controls();
            if (controls.loss_scaling())
            {
                SA_TRY_ASSIGN(made->scaler_,
                              Optim::LossScaler::make(
                                  backend.engine(), setup.pool().tensor(setup.built().loss_scale),
                                  setup.parameters().size(), *controls.loss_scaling()));
                SA_TRY(made->optimizer_->set_loss_scaler(made->scaler_.get()));
            }

            // The average is a keeper before the state starts, so a resume restores its shadows.
            SA_TRY_ASSIGN(const std::optional<Optim::EMAOptions> averaging,
                          Optim::read_ema_section(spec.ema));
            if (averaging)
            {
                SA_TRY_ASSIGN(std::vector<Optim::EMASlot> followed,
                              Train::bind_ema_slots(setup.state()));
                SA_TRY_ASSIGN(made->average_,
                              Optim::WeightEMA::make(backend, std::move(followed), *averaging,
                                                     made->scaler_.get()));
                made->keepers_.push_back(made->average_.get());
                made->average_description_ = Optim::describe_ema(*averaging);
            }

            // The lifecycle lists its keepers before the state starts, as the average does.
            SA_TRY_ASSIGN(made->lifecycle_,
                          RunLifecycle::make(spec, setup.objective().metric_names()));
            if (made->lifecycle_ != nullptr)
            {
                SA_TRY(made->lifecycle_->append_keepers(made->keepers_));
            }

            const IO::RunStateKeepers keepers(made->keepers_.data(), made->keepers_.size());
            IO::RunProgress start;
            SA_TRY(start_state(spec, backend, setup.state(), *made->optimizer_, &start, keepers));

            // A run that does not resume averages from the weights it starts with.
            if (made->average_ != nullptr && spec.resume.empty())
            {
                SA_TRY(made->average_->restart(backend));
            }

            // The run is a row or the fallback run; see applications/programs/README.md.
            made->prepared_.emplace(PreparedRun{
                spec, setup.dataset(), setup.given(), setup.objective(), setup.built(),
                setup.state(), setup.pool(), *made->optimizer_, setup.take_updates(),
                made->schedule(), start, controls.precision(),
            });
            made->prepared_->after_update = made->average_.get();
            made->prepared_->keepers = keepers;

            if (made->lifecycle_ == nullptr)
                return std::move(made);

            if (spec.validation)
            {
                Optim::EvaluationWeights* const evaluated =
                    spec.validation->use_ema ? made->average_.get() : nullptr;
                SA_TRY_ASSIGN(made->validation_,
                              ValidationPass::make(registries, *spec.validation, spec, model_spec,
                                                   backend, setup, evaluated));
            }

            made->lifecycle_->bind(*made->prepared_, made->validation_.get());
            made->prepared_->lifecycle = made->lifecycle_.get();
            return std::move(made);
        }
    } // namespace Apps
} // namespace SushiAI
