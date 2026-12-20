/**************************************************************************/
/* run_footprint.cpp                                                      */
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
 * @file run_footprint.cpp
 * @brief Sums the bytes of a run's state, gradients, kept run state and arenas.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include "run_footprint.hpp"

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>

#include "model_inspection.hpp"
#include "run_preparation.hpp"
#include "training_run.hpp"
#include "training_setup.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Returns the bytes the elements of @p tensor take. */
            [[nodiscard]] std::uint64_t tensor_bytes(const SushiBLAS::Tensor& tensor) noexcept
            {
                if (tensor.num_elements <= 0)
                    return 0;
                return static_cast<std::uint64_t>(tensor.num_elements) * dtype_size(tensor.dtype);
            }

            /** @brief Returns the bytes of every tensor of @p state. */
            [[nodiscard]] std::uint64_t state_bytes(const Optim::RunState& state) noexcept
            {
                std::uint64_t bytes = 0;
                for (const Optim::StateTensor& held : state.tensors)
                    bytes += tensor_bytes(held.tensor);
                return bytes;
            }
        } // namespace

        std::uint64_t arena_bytes(const RunFootprint& footprint) noexcept
        {
            std::uint64_t bytes = 0;
            for (const Graph::Arena& arena : footprint.arenas)
                bytes += arena.bytes;
            return bytes;
        }

        std::uint64_t total_bytes(const RunFootprint& footprint) noexcept
        {
            return footprint.parameters + footprint.buffers + footprint.gradients
                   + footprint.optimizer_state + footprint.kept_state + arena_bytes(footprint);
        }

        Result<RunFootprint> measure_footprint(RunBuild& build)
        {
            PreparedRun& run = build.prepared();
            RunFootprint footprint;

            for (const NN::StateEntry& entry : run.state.entries())
            {
                std::uint64_t& kind = entry.kind == NN::StateKind::Parameter ? footprint.parameters
                                                                             : footprint.buffers;
                kind += entry_bytes(entry);
            }

            for (const Optim::ParameterSlot& slot : build.setup().parameters())
                footprint.gradients += tensor_bytes(slot.gradient);

            SA_TRY_ASSIGN(const Optim::RunState optimizer_state, run.optimizer.run_state());
            footprint.optimizer_state = state_bytes(optimizer_state);

            for (Optim::RunStateKeeper* const keeper : run.keepers)
            {
                Optim::RunState kept;
                SA_TRY(keeper->append_run_state(kept));
                footprint.kept_state += state_bytes(kept);
            }

            if (run.pool.has_plan())
            {
                const SushiRuntime::span<const Graph::Arena> arenas =
                    run.pool.arenas().plan().arenas();
                footprint.arenas.assign(arenas.begin(), arenas.end());
            }

            return std::move(footprint);
        }
    } // namespace Apps
} // namespace SushiAI
