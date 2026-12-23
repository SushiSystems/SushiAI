/**************************************************************************/
/* batch_feed.cpp                                                         */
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
 * @file batch_feed.cpp
 * @brief Implements feed_batch.
 * @author Mustafa Garip
 */

#include <SushiAI/train/batch_feed.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>

#include <SushiAI/execution/execution.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/train/extra_input_copy.hpp>
#include <SushiAI/train/feed.hpp>
#include <SushiAI/train/leaf_writes.hpp>

namespace SushiAI
{
    namespace Train
    {
        Status feed_batch(ExecutionBackend& backend, const Data::Batch& batch,
                          const Objective& objective, const FedLeaves& leaves,
                          Graph::TensorPool& pool, std::vector<NamedFeed>& feeds) noexcept
        {
            SushiBLAS::Tensor& inputs = pool.tensor(leaves.inputs);
            SA_TRY(check_feed(batch.inputs, inputs, "inputs"));

            // No task is recorded here, so the objective may write its leaves on the host.
            {
                SA_ZONE("host", "feed");
                SA_TRY(mark_leaves_unwritten(leaves.objective, pool));
                SA_TRY(objective.feed(batch, leaves.objective, pool));
                SA_TRY(require_leaves_written(leaves.objective, pool));
            }

            // The minibatch inputs are copied into the fixed address buffer the plan reads.
            SA_ZONE("copy", "input");
            return SushiAI::Detail::record_and_run(backend,
                                                   [&](SushiBLAS::TaskRecorder& recorder)
            {
                SushiBLAS::BLASOps blas(recorder);
                blas.copy(batch.inputs, inputs);

                // The extra inputs are read from the batch and copied beside the model input.
                return copy_extra_inputs(leaves.extra_inputs, batch, pool, blas, feeds);
            });
        }

    } // namespace Train
} // namespace SushiAI
