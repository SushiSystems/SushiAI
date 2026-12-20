/**************************************************************************/
/* run_state_snapshot.hpp                                                 */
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
 * @file run_state_snapshot.hpp
 * @brief Declares the host copy of what a run state keeper keeps, which is given back to it.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/train/tensor_snapshot.hpp>

namespace SushiAI
{
    namespace Optim
    {
        class RunStateKeeper;
    } // namespace Optim

    namespace Train
    {
        /**
         * @class RunStateSnapshot
         * @brief Holds the tensors and the scalars a RunStateKeeper kept when it was taken and
         *        gives them back to that keeper.
         */
        class RunStateSnapshot final
        {
            public:
                /**
                 * @brief Copies the run state of @p keeper to host memory.
                 * @param keeper Outlives the snapshot.
                 * @return The snapshot, the failure of the keeper's listing, or what
                 *         TensorSnapshot::take() returns.
                 */
                [[nodiscard]] static Result<RunStateSnapshot> take(
                    Optim::RunStateKeeper& keeper) noexcept;

                /**
                 * @brief Writes the tensors back and hands the scalars to the keeper.
                 * @return Success, what TensorSnapshot::restore() returns, or what the keeper
                 *         refuses of its own scalars.
                 */
                [[nodiscard]] Status restore() const noexcept;

            private:
                /** @brief Holds @p keeper and what it kept. */
                RunStateSnapshot(Optim::RunStateKeeper& keeper, TensorSnapshot tensors,
                                 std::vector<Optim::StateScalar> scalars) noexcept;

                Optim::RunStateKeeper* keeper_;           /**< Whose state this is. */
                TensorSnapshot tensors_;                  /**< The state tensors. */
                std::vector<Optim::StateScalar> scalars_; /**< The state scalars. */
        };
    } // namespace Train
} // namespace SushiAI
