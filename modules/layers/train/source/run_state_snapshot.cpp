/**************************************************************************/
/* run_state_snapshot.cpp                                                 */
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
 * @file run_state_snapshot.cpp
 * @brief Copies the run state of a keeper to host memory and gives it back.
 * @author Mustafa Garip
 */

#include <SushiAI/train/run_state_snapshot.hpp>

#include <utility>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        RunStateSnapshot::RunStateSnapshot(Optim::RunStateKeeper& keeper, TensorSnapshot tensors,
                                           std::vector<Optim::StateScalar> scalars) noexcept
            : keeper_(&keeper), tensors_(std::move(tensors)), scalars_(std::move(scalars))
        {

        }

        Result<RunStateSnapshot> RunStateSnapshot::take(Optim::RunStateKeeper& keeper) noexcept
        {
            Optim::RunState state;
            SA_TRY(keeper.append_run_state(state));

            std::vector<SushiBLAS::Tensor> tensors;

            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                tensors.reserve(state.tensors.size());

                for (const Optim::StateTensor& kept : state.tensors)
                    tensors.push_back(kept.tensor);

                return Status();
            }));

            SA_TRY_ASSIGN(TensorSnapshot copied,
                          TensorSnapshot::take(SushiRuntime::span<const SushiBLAS::Tensor>(
                              tensors.data(), tensors.size())));

            return RunStateSnapshot(keeper, std::move(copied), std::move(state.scalars));
        }

        Status RunStateSnapshot::restore() const noexcept
        {
            SA_TRY(tensors_.restore());

            return keeper_->restore_run_scalars(SushiRuntime::span<const Optim::StateScalar>(
                scalars_.data(), scalars_.size()));
        }
    } // namespace Train
} // namespace SushiAI
