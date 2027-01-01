/**************************************************************************/
/* parameter_narrowing.cpp                                                */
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
 * @file parameter_narrowing.cpp
 * @brief Implements narrow_parameters.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/parameter_narrowing.hpp>

#include <algorithm>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/ops/ops.hpp>

#include "value_readers.hpp"

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Marks the values something outside the graph reads by id. */
            [[nodiscard]] std::vector<bool> marked(const Graph& graph,
                                                   SushiRuntime::span<const ValueID> observed)
            {
                std::vector<bool> marks(graph.value_count(), false);
                for (const ValueID value : observed)
                    marks[value] = true;

                return marks;
            }

            /** @brief Returns the one narrower type every reader casts @p leaf to, or nothing. */
            [[nodiscard]] std::optional<DType> narrow_type_of(const Graph& graph, ValueID leaf,
                                                              const std::vector<NodeID>& readers,
                                                              const std::vector<bool>& observed)
            {
                if (readers.empty() || observed[leaf])
                    return std::nullopt;

                const DType dtype = graph.value(graph.node(readers.front()).outputs[0]).dtype;
                const bool all_cast = std::all_of(
                    readers.begin(), readers.end(), [&](NodeID id)
                    {
                        const ValueID result = graph.node(id).outputs[0];
                        return graph.node(id).op == Ops::K_CAST.id && !observed[result]
                            && graph.value(result).dtype == dtype;
                    });
                return all_cast && dtype_size(dtype) < dtype_size(graph.value(leaf).dtype)
                    ? std::optional<DType>(dtype)
                    : std::nullopt;
            }
        } // namespace

        std::size_t narrow_parameters(Graph& graph,
                                      SushiRuntime::span<const ValueID> observed) noexcept
        {
            const Detail::ValueReaders readers(graph, observed,
                                               "the observed list of narrow_parameters");
            const std::vector<bool> outside = marked(graph, observed);

            Graph rewritten = graph.without_nodes();
            std::vector<ValueID> stands_for(graph.value_count());
            std::iota(stands_for.begin(), stands_for.end(), ValueID{0});
            std::vector<bool> dropped(graph.node_count(), false);
            std::size_t narrowed = 0;
            for (const std::pair<StateID, ValueID>& bound : graph.state_leaves())
            {
                const ValueID leaf = bound.second;
                const std::optional<DType> dtype =
                    narrow_type_of(graph, leaf, readers.of(leaf), outside);
                if (!dtype.has_value())
                    continue;

                rewritten.value(leaf).dtype = *dtype;
                ++narrowed;
                for (const NodeID id : readers.of(leaf))
                {
                    dropped[id] = true;
                    stands_for[graph.node(id).outputs[0]] = leaf;
                }
            }

            if (narrowed == 0)
                return 0;

            for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
            {
                if (dropped[id])
                    continue;

                Node node = graph.node(id);
                for (ValueID& in : node.inputs)
                    in = stands_for[in];
                rewritten.add_node(node.op, std::move(node.inputs), std::move(node.outputs),
                                   node.attributes);
            }

            graph = std::move(rewritten);
            return narrowed;
        }
    } // namespace Graph
} // namespace SushiAI
