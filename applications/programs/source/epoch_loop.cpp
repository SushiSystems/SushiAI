/**************************************************************************/
/* epoch_loop.cpp                                                         */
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
 * @file epoch_loop.cpp
 * @brief Implements run_epochs.
 * @author Mustafa Garip
 */

#include "epoch_loop.hpp"

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/optim/apply_step_schedule.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/profile/timelines.hpp>
#include <SushiAI/train/update_cycle.hpp>

#include "stop_request.hpp"

namespace SushiAI
{
    namespace Apps
    {
        Result<LoopEnd> run_epoch_loop(const EpochPlan& plan, const EpochSteps& steps,
                                       const StopRequest* stop)
        {
            SA_TRY(Train::check_batches_per_update(plan.accumulation));
            SA_FAIL_IF(plan.accumulation > 1 && !steps.apply_update,
                       StatusCode::InvalidDescription,
                       "this run applies an update in every batch, so it cannot read {} "
                       "batches per update; remove 'grad_accum_steps' from the training file",
                       plan.accumulation);

            const std::int64_t last_epoch = plan.to_epoch == 0 ? plan.epochs : plan.to_epoch;
            std::int64_t updates = plan.updates_before;
            bool stopped = false;
            for (std::int64_t epoch = plan.from_epoch; epoch <= last_epoch; ++epoch)
            {
                UpdateAt last{epoch, 0, updates};
                if (steps.enter_epoch)
                    steps.enter_epoch(plan.first_epoch + epoch - 1);

                const std::size_t first = epoch == 1 ? plan.first_batch : 0;
                Train::UpdateCycle cycle(plan.accumulation);
                for (std::size_t index = first; index < plan.batches; ++index)
                {
                    Profile::mark_period(Profile::Timeline::TrainStep);
                    if (cycle.opens_update() && steps.set_rate)
                        steps.set_rate();

                    SA_TRY(steps.run_step(index));
                    if (!cycle.closes_update(index + 1 == plan.batches))
                        continue;

                    if (steps.apply_update)
                        SA_TRY(steps.apply_update());

                    ++updates;
                    last = UpdateAt{epoch, index, updates};
                    if (steps.after_update)
                        SA_TRY(steps.after_update(last));
                    stopped = stop != nullptr && stop->is_requested();
                    if (stopped && index + 1 != plan.batches)
                        return LoopEnd{epoch - 1, index + 1, true, false, updates};
                }
                if (is_reported_epoch(epoch, plan.epochs))
                    steps.report(epoch, plan.epochs);
                bool goes_on = true;
                if (steps.after_epoch)
                {
                    SA_TRY_ASSIGN(goes_on, steps.after_epoch(last));
                }
                if (!goes_on)
                    return LoopEnd{epoch, 0, false, true, updates};
                if (stopped && epoch != plan.epochs)
                    return LoopEnd{epoch, 0, true, false, updates};
            }
            return LoopEnd{last_epoch, 0, false, false, updates};
        }

        Result<LoopEnd> run_epochs(const PreparedRun& run, const EpochSteps& steps)
        {
            EpochPlan plan;
            plan.epochs = run.spec.epochs;
            plan.first_epoch = static_cast<std::int64_t>(run.start.epoch);
            plan.first_batch = static_cast<std::size_t>(run.start.batch);
            plan.batches = run.dataset.batch_count();
            plan.accumulation = static_cast<std::size_t>(run.spec.grad_accum_steps);
            plan.from_epoch = run.from_epoch;
            plan.to_epoch = run.to_epoch;
            plan.updates_before = run.updates_before;
            if (!steps.apply_update)
                SA_TRY(check_update_per_batch(run));

            Data::begin_run(run.dataset, plan.first_epoch + plan.epochs);
            EpochSteps scheduled = steps;
            if (run.schedule != nullptr)
            {
                scheduled.set_rate = [&run]()
                {
                    SA_ZONE("optim", "schedule");
                    Optim::apply_step_schedule(*run.schedule, run.optimizer);
                };
            }

            return run_epoch_loop(plan, scheduled, run.stop);
        }

        IO::RunProgress progress_behind(const PreparedRun& run, std::size_t step_runs,
                                        const LoopEnd& end) noexcept
        {
            IO::RunProgress progress = finished_progress(run, step_runs, end.epochs);
            progress.batch = static_cast<std::uint64_t>(end.next_batch);
            return progress;
        }

    } // namespace Apps
} // namespace SushiAI
