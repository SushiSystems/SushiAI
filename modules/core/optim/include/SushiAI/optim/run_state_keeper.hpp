/**************************************************************************/
/* run_state_keeper.hpp                                                   */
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
 * @file run_state_keeper.hpp
 * @brief Declares RunStateKeeper, the interface of what a run saves beside its optimizer.
 * @author Mustafa Garip
 * @see modules/core/optim/README.md
 */

#pragma once

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/run_state.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @class RunStateKeeper
         * @brief Lists and restores the state an object keeps across the updates of a run.
         */
        class RunStateKeeper
        {
            public:
                virtual ~RunStateKeeper() = default;

                /**
                 * @brief Appends the tensors and the scalars this object keeps to @p state.
                 * @return Success, or OutOfMemory when the listing cannot grow.
                 */
                [[nodiscard]] virtual Status append_run_state(RunState& state) noexcept = 0;

                /**
                 * @brief Takes the values of the scalars this object keeps from @p scalars.
                 * @param scalars May also hold the scalars of other keepers, which are left.
                 * @return Incompatible, naming the scalar, for one that is missing or of the
                 *         other kind.
                 */
                [[nodiscard]] virtual Status restore_run_scalars(
                    SushiRuntime::span<const StateScalar> scalars) noexcept = 0;
        };
    } // namespace Optim
} // namespace SushiAI
