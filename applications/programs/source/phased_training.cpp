/**************************************************************************/
/* phased_training.cpp                                                    */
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
 * @file phased_training.cpp
 * @brief Implements the loop over the freeze phases of a run.
 * @author Mustafa Garip
 */

#include "phased_training.hpp"

#include <cstdint>
#include <iostream>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/train/freeze_phases.hpp>
#include <SushiLog/text/text_format.hpp>

namespace SushiAI
{
    namespace Apps
    {
        Result<PhasedSummary> train_phases(RunBuild& build, const PhaseTraining& train,
                                           bool single_phase_only, const StopRequest* stop)
        {
            const PreparedRun& first = build.prepared();
            const auto start_epoch = static_cast<std::int64_t>(first.start.epoch);
            const std::int64_t epochs = first.spec.epochs;
            std::size_t step_runs = static_cast<std::size_t>(first.start.step_runs);

            SA_TRY_ASSIGN(const std::vector<Train::FreezePhase> phases,
                          Train::plan_freeze_phases(build.freeze_rules(), start_epoch, epochs));
            SA_FAIL_IF(single_phase_only && phases.size() > 1, StatusCode::Unsupported,
                       "a freeze rule thaws at epoch {}, inside this run, and a cluster run "
                       "cannot rebuild its step",
                       phases.front().end_epoch);

            PhasedSummary summary;
            std::int64_t updates = 0;
            for (const Train::FreezePhase& phase : phases)
            {
                SA_TRY(build.thaw(phase.first_epoch, step_runs));
                PreparedRun& run = build.prepared();
                run.from_epoch = phase.first_epoch - start_epoch + 1;
                run.to_epoch = phase.end_epoch - start_epoch;
                run.updates_before = updates;
                run.stop = stop;
                if (phases.size() > 1)
                {
                    std::cout << SushiLog::format_text("phase: epochs {} to {} of {}\n",
                                                       run.from_epoch, run.to_epoch, epochs);
                }

                SA_TRY_ASSIGN(summary.last, train(run));
                SA_FAIL_IF(summary.last.compile_count != 1, StatusCode::InvalidDescription,
                           "the step was compiled {} times", summary.last.compile_count);
                summary.compiles += summary.last.compile_count;
                ++summary.phases;
                step_runs = static_cast<std::size_t>(summary.last.progress.step_runs);
                updates = summary.last.updates;
                if (summary.last.interrupted || summary.last.ended_early)
                    break;
            }

            return summary;
        }

    } // namespace Apps
} // namespace SushiAI
