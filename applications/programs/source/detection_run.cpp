/**************************************************************************/
/* detection_run.cpp                                                      */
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
 * @file detection_run.cpp
 * @brief Implements run_detection.
 * @author Mustafa Garip
 */

#include "detection_run.hpp"

#include <SushiAI/data/epoch.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/train/input_match.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/vision/training/truth_from_roles.hpp>

#include "epoch_loop.hpp"
#include "run_lifecycle.hpp"

namespace SushiAI
{
    namespace Apps
    {
        Train::BatchStepOptions detection_step_options(
            const PreparedRun& run, const std::shared_ptr<Train::UpdatePlan>& update)
        {
            Train::BatchStepOptions options;
            options.batches_per_update = static_cast<std::size_t>(run.spec.grad_accum_steps);
            options.update = update;
            options.sharpness = run.sharpness;
            options.step.after_update = update ? nullptr : run.after_update;
            return options;
        }

        Result<RunSummary> run_detection(const PreparedRun& run, DetectionFamily& family)
        {
            SA_TRY(check_start_batch(run));
            SA_TRY_ASSIGN(const Data::InputDescription required, family.input_description());
            SA_TRY(Train::match_input(required, run.dataset));

            Vision::Training::DetectionRunPlan plan;
            plan.epochs = run.spec.epochs;
            plan.first_epoch = static_cast<std::int64_t>(run.start.epoch);
            plan.first_batch = static_cast<std::size_t>(run.start.batch);
            SA_TRY(Vision::Training::check_detection_run(run.dataset, family.subject(), plan));
            SA_TRY(family.restore_run_count(static_cast<std::size_t>(run.start.step_runs)));

            // The horizon is the whole run's, whatever phase of it this step trains.
            const std::int64_t horizon = plan.first_epoch + plan.epochs;

            // One batch and one truth for the run, so both keep their storage between batches.
            Data::Batch batch;
            Vision::Detect::GroundTruthBatch truth;

            EpochSteps steps;
            steps.enter_epoch = [&run, &family, horizon](std::int64_t epoch_index)
            {
                Data::begin_epoch(run.dataset, epoch_index);
                family.enter_epoch(epoch_index, horizon);
            };
            steps.run_step = [&run, &family, &batch, &truth](std::size_t index) -> Status
            {
                {
                    SA_ZONE("data", "read");
                    SA_TRY(run.dataset.read(index, batch));
                }
                {
                    SA_ZONE("host", "feed");
                    SA_TRY(Vision::Training::truth_from_roles(batch, truth));
                }

                Train::StepMetrics last;
                SA_TRY_ASSIGN(last.loss, family.run_batch(batch, truth));
                if (run.lifecycle == nullptr)
                    return Status();

                return run.lifecycle->after_step(last, index);
            };
            if (run.spec.grad_accum_steps > 1)
            {
                steps.apply_update = [&family]() -> Status
                {
                    return family.apply_update();
                };
            }
            steps.report = [&run, &family](std::int64_t epoch, std::int64_t epochs)
            {
                family.print_epoch(epoch, epochs, run.optimizer.learning_rate());
            };
            steps.after_update = [&run, &family](const UpdateAt& at) -> Status
            {
                return checkpoint_after_update(run, at, family.run_count());
            };
            if (run.lifecycle != nullptr)
            {
                steps.after_epoch = [&run, &family](const UpdateAt& at)
                {
                    return run.lifecycle->after_epoch(at, family.run_count());
                };
            }

            SA_TRY_ASSIGN(const LoopEnd end, run_epochs(run, steps));

            RunSummary summary;
            summary.progress = progress_behind(run, family.run_count(), end);
            summary.interrupted = end.interrupted;
            summary.ended_early = end.ended;
            summary.updates = end.updates;
            return summary;
        }
    } // namespace Apps
} // namespace SushiAI
