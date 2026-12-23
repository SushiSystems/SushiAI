/**************************************************************************/
/* phased_training.hpp                                                    */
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
 * @file phased_training.hpp
 * @brief Declares the loop over the freeze phases of a run.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "phased_training.hpp".
 */

#pragma once

#include <cstddef>
#include <functional>
#include <SushiAI/failure/result.hpp>
#include "run_preparation.hpp"
#include "training_run.hpp"

namespace SushiAI
{
    namespace Apps
    {
        class StopRequest;

        /** @brief Trains the phase a PreparedRun names and reports where it stands. */
        using PhaseTraining = std::function<Result<RunSummary>(PreparedRun&)>;

        /** @brief Holds what the phases of a run report together. */
        struct PhasedSummary
        {
            RunSummary last;          /**< What the last phase reported. */
            std::size_t compiles = 0; /**< The steps compiled, one for each phase run. */
            std::size_t phases = 0;   /**< The phases run. */
        };

        /**
         * @brief Trains every freeze phase of @p build, rebuilding the step at each thaw.
         * @param train Runs one phase, honouring from_epoch and to_epoch of its PreparedRun.
         * @param single_phase_only True for a run that cannot; a thaw inside it is refused.
         * @param stop Set on every phase's PreparedRun; null never ends a run.
         * @return The reports, or Unsupported, or the first failure of a rebuild or a phase.
         */
        [[nodiscard]] Result<PhasedSummary> train_phases(RunBuild& build,
                                                         const PhaseTraining& train,
                                                         bool single_phase_only,
                                                         const StopRequest* stop);

    } // namespace Apps
} // namespace SushiAI
