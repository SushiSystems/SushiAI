/**************************************************************************/
/* rate_find_program.cpp                                                  */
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
 * @file rate_find_program.cpp
 * @brief Builds what a training file describes, sweeps its learning rate and prints the curve.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "lr_find.cpp".
 */

#include "rate_find_program.hpp"

#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/pattern_group_assigner.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/trainer_sweep_step.hpp>

#include "registries.hpp"
#include "run_header_text.hpp"
#include "run_preparation.hpp"
#include "run_start.hpp"
#include "trainer_run.hpp"
#include "training_run.hpp"
#include "training_setup.hpp"
#include "work_sharing_setting.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /**
             * @brief Lists the tensor of every parameter and buffer of @p state.
             * @return The tensors in entry order, or the failure of a lookup.
             */
            [[nodiscard]] Result<std::vector<SushiBLAS::Tensor>> state_tensors(
                NN::ModelState& state)
            {
                std::vector<SushiBLAS::Tensor> tensors;
                tensors.reserve(state.entries().size());
                for (const NN::StateEntry& entry : state.entries())
                {
                    SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor,
                                  state.tensor(entry.state));
                    tensors.push_back(*tensor);
                }
                return std::move(tensors);
            }
        } // namespace

        Config::TrainSpec sweep_spec(const Config::TrainSpec& spec)
        {
            Config::TrainSpec swept = spec;

            if (!spec.resume.empty())
            {
                swept.weights = spec.resume;
                swept.resume.clear();
            }

            swept.ema = Config::Value();
            // A sweep sets each rate itself, so nothing ramps and no rule keeps a start rate.
            swept.warmup = Config::Value();
            swept.parameter_groups = Train::without_warmup_starts(spec.parameter_groups);
            swept.validation.reset();
            swept.early_stopping = Config::Value();
            swept.checkpoint_policy = Config::Value();
            swept.spike_guard = Config::Value();
            swept.metric_sinks = Config::Value();
            swept.checkpoint.clear();
            swept.averaged_weights.clear();
            swept.adapter_checkpoint.clear();
            swept.checkpoint_every = Config::CheckpointEvery();
            swept.save_on_signal = false;

            return swept;
        }

        Status check_rate_find_file(std::string_view origin, const Config::TrainSpec& spec)
        {
            SA_FAIL_IF(!spec.cluster.is_null(), StatusCode::Unsupported,
                       "'{}' has a 'cluster' section, and a range test runs on one machine; "
                       "run it on the file without the section",
                       origin);
            SA_FAIL_IF(spec.teacher && spec.teacher->averaged, StatusCode::Unsupported,
                       "'{}' has an averaged 'teacher', and a range test leaves the 'ema' it reads "
                       "out; run it on the file without the teacher",
                       origin);

            return Config::check_start(spec, origin);
        }

        Result<RateFindOutcome> find_rate_of_file(std::string_view origin,
                                                  const Config::TrainSpec& spec,
                                                  ExecutionBackend& backend,
                                                  const Train::RateSweepOptions& sweep)
        {
            SA_TRY_ASSIGN(const Train::LRFinder finder, Train::LRFinder::make(sweep));
            SA_TRY(check_rate_find_file(origin, spec));

            // Set before any graph is built, as Engine::set_work_sharing requires.
            apply_work_sharing(spec, backend.engine());
            backend.engine().set_product_precision(spec.product_precision);
            SA_TRY_ASSIGN(const Config::ModelSpec model_spec,
                          Config::load_model(spec.model_path));
            SA_TRY_ASSIGN(const Registries registries, compose_registries());
            SA_FAIL_IF(registries.runs.find(spec.objective_type) != nullptr,
                       StatusCode::Unsupported,
                       "the objective '{}' of '{}' trains through a step of its own, which a "
                       "range test does not drive",
                       spec.objective_type, origin);

            const Config::TrainSpec swept = sweep_spec(spec);
            SA_TRY_ASSIGN(const std::unique_ptr<RunBuild> build,
                          prepare_run(registries, origin, swept, model_spec, backend,
                                      SetupScope::Step));
            PreparedRun& run = build->prepared();
            SA_TRY_ASSIGN(const std::unique_ptr<Train::Trainer> trainer,
                          make_run_trainer(backend, run));
            SA_TRY_ASSIGN(Train::TrainerSweepStep step,
                          Train::TrainerSweepStep::make(*trainer, run.optimizer, run.dataset));

            RateFindOutcome outcome;
            outcome.learnable_scalars = learnable_scalars(run.state.entries());
            SA_TRY_ASSIGN(const std::vector<SushiBLAS::Tensor> state, state_tensors(run.state));
            SA_TRY_ASSIGN(outcome.curve,
                          finder.run(run.optimizer, step,
                                     SushiRuntime::span<const SushiBLAS::Tensor>(state.data(),
                                                                                 state.size()),
                                     run.keepers));
            outcome.compile_count = trainer->compile_count();
            outcome.weights = describe_start(swept);
            outcome.objective = std::string(run.objective.name());
            outcome.data = SushiLog::format_text("{} ({} x {})", run.dataset.name(),
                                                 run.dataset.batch_count(),
                                                 run.dataset.batch_size());

            Result<Train::RateSuggestion> suggested = Train::suggest_rate(
                SushiRuntime::span<const Train::SweepPoint>(outcome.curve.points.data(),
                                                            outcome.curve.points.size()));

            if (suggested.has_value())
                outcome.suggestion = suggested.value();
            else
                outcome.unsuggested = suggested.status().message();

            return std::move(outcome);
        }

        void print_rate_find(std::ostream& out, std::string_view origin,
                             const Config::TrainSpec& spec,
                             const Train::RateSweepOptions& sweep,
                             const RateFindOutcome& outcome)
        {
            out << "sushiai lr-find\n"
                << "----------------------------------------------------------------\n"
                << SushiLog::format_text("Config     : {}\n", origin)
                << SushiLog::format_text("Model      : {} ({} learnable scalars)\n",
                                         spec.model_path.string(), outcome.learnable_scalars)
                << SushiLog::format_text("Weights    : {}\n", outcome.weights)
                << SushiLog::format_text("Objective  : {}\n", outcome.objective)
                << SushiLog::format_text("Data       : {}\n", outcome.data)
                << SushiLog::format_text("Optimizer  : {}\n", spec.optimizer_type)
                << SushiLog::format_text("Update     : {}\n",
                                         describe_update(spec.grad_accum_steps))
                << SushiLog::format_text("Sweep      : {} steps from {} to {}\n\n", sweep.steps,
                                         SushiLog::general(sweep.min_rate),
                                         SushiLog::general(sweep.max_rate))
                << "  step          rate          loss      smoothed\n";

            std::size_t number = 0;

            for (const Train::SweepPoint& point : outcome.curve.points)
            {
                out << SushiLog::format_text(
                    "  {}  {}  {}  {}\n", SushiLog::right(++number, 4),
                    SushiLog::right(SushiLog::scientific(point.rate, 4), 12),
                    SushiLog::right(SushiLog::fixed(point.loss, 6), 12),
                    SushiLog::right(SushiLog::fixed(point.smoothed, 6), 12));
            }

            if (outcome.curve.ended_early)
                out << SushiLog::format_text("\nended early after {} of {} steps\n",
                                             outcome.curve.points.size(), sweep.steps);

            out << "\n";

            if (outcome.suggestion.has_value())
            {
                out << SushiLog::format_text("steepest fall : rate {}\n",
                                             SushiLog::general(outcome.suggestion->steepest_rate))
                    << SushiLog::format_text("lowest loss   : rate {}\n",
                                             SushiLog::general(outcome.suggestion->lowest_rate))
                    << SushiLog::format_text("suggested     : \"learning_rate\": {}\n",
                                             SushiLog::general(outcome.suggestion->base_rate));
            }
            else
            {
                out << SushiLog::format_text("no rate suggested: {}\n", outcome.unsuggested);
            }

            out << SushiLog::format_text("\ncompiles: {}\n", outcome.compile_count);
        }
    } // namespace Apps
} // namespace SushiAI
