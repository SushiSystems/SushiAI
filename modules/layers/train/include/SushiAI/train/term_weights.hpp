/**************************************************************************/
/* term_weights.hpp                                                       */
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
 * @file term_weights.hpp
 * @brief Declares how a composite objective weighs the losses of its terms.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/train/objective.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Weighs the loss of each term of a composite, by constants or by leaves. */
        class TermWeights
        {
            public:
                virtual ~TermWeights() = default;

                /** @brief Declares the leaves the weights are read from, when it has any. */
                virtual void declare(const Graph::GraphBuilder& builder,
                                     ObjectiveLeaves& leaves) const = 0;

                /** @brief Emits @p loss, a [1] value, times the weight of term @p index. */
                [[nodiscard]] virtual Graph::Traced weigh(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    Graph::ValueID loss, std::size_t index,
                    const ObjectiveLeaves& leaves) const noexcept = 0;

                /** @brief Writes this step's weights into the leaves declare() added. */
                [[nodiscard]] virtual Status feed(const ObjectiveLeaves& leaves,
                                                  Graph::TensorPool& pool) const = 0;
        };

        /**
         * @brief Returns constant weights, built into the graph; a weight of 1 emits no node.
         * @param weights One per term, in term order.
         */
        [[nodiscard]] Result<std::unique_ptr<const TermWeights>> make_fixed_term_weights(
            std::vector<double> weights) noexcept;

    } // namespace Train
} // namespace SushiAI
