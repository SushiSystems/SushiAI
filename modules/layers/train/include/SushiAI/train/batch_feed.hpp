/**************************************************************************/
/* batch_feed.hpp                                                         */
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
 * @file batch_feed.hpp
 * @brief Declares the write of one batch into the leaves a training graph reads.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/input_leaves.hpp>
#include <SushiAI/train/extra_inputs.hpp>
#include <SushiAI/train/objective.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Train
    {
        /** @brief Names the values of a traced step a batch is written into. */
        struct FedLeaves
        {
            Graph::ValueID inputs = Graph::K_NO_VALUE; /**< The model input leaf. */
            const ObjectiveLeaves& objective;          /**< The leaves the objective fills. */
            SushiRuntime::span<const NN::InputLeaf> extra_inputs; /**< Filled by role. */
        };

        /**
         * @brief Feeds the objective's leaves and copies the inputs of @p batch into @p pool.
         * @param feeds Scratch the call clears and fills; the caller keeps it to reuse.
         * @return Success, the objective's failure, or Incompatible for a batch tensor whose
         *         shape or element type differs from its leaf.
         */
        [[nodiscard]] Status feed_batch(ExecutionBackend& backend, const Data::Batch& batch,
                                        const Objective& objective, const FedLeaves& leaves,
                                        Graph::TensorPool& pool,
                                        std::vector<NamedFeed>& feeds) noexcept;

    } // namespace Train
} // namespace SushiAI
