/**************************************************************************/
/* slice_sum_joining.cpp                                                  */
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
 * @file slice_sum_joining.cpp
 * @brief Implements the search for sums of padded channel slices, and the rewrite.
 * @author Mustafa Garip
 */

#include "slice_sum_joining.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>
#include <SushiAI/ops/ops.hpp>

#include "value_readers.hpp"

namespace SushiAI
{
    namespace Graph
    {
        namespace Detail
        {
            namespace
            {
                /** @brief Holds one term of a sum: a slice between blocks of zeros. */
                struct PaddedSlice
                {
                    ValueID slice = K_NO_VALUE; /**< The value between the zeros. */
                    std::int64_t first = 0;     /**< The channel it starts at. */
                    std::int64_t channels = 0;  /**< How many channels it fills. */
                    NodeID padding = K_NO_NODE; /**< The concatenation that pads it. */
                };

                /** @brief Holds one sum and the terms it adds, in the order of their channels. */
                struct SliceSum
                {
                    NodeID last = K_NO_NODE;         /**< The addition that writes the sum. */
                    std::vector<NodeID> additions;   /**< Every addition of the sum. */
                    std::vector<PaddedSlice> slices; /**< The terms. */
                };

                /** @brief Finds the sums of padded slices of one graph. */
                class SliceSumFinder final
                {
                    public:
                        /** @brief Borrows the graph and the readers of its values. */
                        SliceSumFinder(const Graph& graph, const ValueReaders& readers) noexcept
                            : graph_(graph), readers_(readers)
                        {

                        }

                        /** @brief Returns the sum node @p id ends, or nothing when it ends none. */
                        [[nodiscard]] std::optional<SliceSum> find(NodeID id) const
                        {
                            if (!is_addition(id) || is_inside_a_sum(id))
                                return std::nullopt;

                            SliceSum sum;
                            sum.last = id;
                            sum.additions.push_back(id);
                            for (std::size_t at = 0; at < sum.additions.size(); ++at)
                            {
                                for (const ValueID term : graph_.node(sum.additions[at]).inputs)
                                {
                                    const NodeID producer = graph_.value(term).producer;
                                    if (producer == K_NO_NODE || readers_.sole(term) == K_NO_NODE)
                                        return std::nullopt;

                                    if (is_addition(producer))
                                    {
                                        sum.additions.push_back(producer);
                                        continue;
                                    }

                                    std::optional<PaddedSlice> slice = padded_slice(producer);
                                    if (!slice)
                                        return std::nullopt;
                                    sum.slices.push_back(*slice);
                                }
                            }

                            const Shape& shape = graph_.value(graph_.node(id).outputs[0]).shape;
                            if (!fills_once(sum.slices, shape[K_CHANNEL_AXIS]))
                                return std::nullopt;
                            return sum;
                        }

                    private:
                        /** @brief The channel axis of an NHWC image. */
                        static constexpr std::int32_t K_CHANNEL_AXIS = 3;

                        /** @brief Tells whether node @p id adds two values of one shape. */
                        [[nodiscard]] bool is_addition(NodeID id) const noexcept
                        {
                            const OpID op = graph_.node(id).op;
                            return op == Ops::K_ADD.id || op == Ops::K_ACCUMULATE.id;
                        }

                        /** @brief Tells whether one other addition alone reads @p id's result. */
                        [[nodiscard]] bool is_inside_a_sum(NodeID id) const noexcept
                        {
                            const NodeID reader = readers_.sole(graph_.node(id).outputs[0]);
                            return reader != K_NO_NODE && is_addition(reader);
                        }

                        /** @brief Tells whether @p value is a block of zeros. */
                        [[nodiscard]] bool is_zero(ValueID value) const noexcept
                        {
                            const NodeID producer = graph_.value(value).producer;
                            return producer != K_NO_NODE
                                && graph_.node(producer).op == Ops::K_ZERO.id;
                        }

                        /** @brief Returns the slice node @p id pads, or nothing if it pads none. */
                        [[nodiscard]] std::optional<PaddedSlice> padded_slice(NodeID id) const
                        {
                            const Node& node = graph_.node(id);
                            if (node.op != Ops::K_CONCAT_CHANNELS.id)
                                return std::nullopt;

                            PaddedSlice found;
                            found.padding = id;
                            std::int64_t channel = 0;
                            for (const ValueID part : node.inputs)
                            {
                                const std::int64_t channels =
                                    graph_.value(part).shape[K_CHANNEL_AXIS];
                                if (!is_zero(part))
                                {
                                    if (found.slice != K_NO_VALUE)
                                        return std::nullopt;
                                    found.slice = part;
                                    found.first = channel;
                                    found.channels = channels;
                                }
                                channel += channels;
                            }

                            if (found.slice == K_NO_VALUE)
                                return std::nullopt;
                            return found;
                        }

                        /**
                         * @brief Orders @p slices by their channels and tells whether they fill
                         *        @p channels once each.
                         */
                        [[nodiscard]] static bool fills_once(std::vector<PaddedSlice>& slices,
                                                             std::int64_t channels)
                        {
                            std::sort(slices.begin(), slices.end(),
                                      [](const PaddedSlice& a, const PaddedSlice& b)
                                      { return a.first < b.first; });

                            std::int64_t next = 0;
                            for (const PaddedSlice& slice : slices)
                            {
                                if (slice.first != next)
                                    return false;
                                next += slice.channels;
                            }
                            return next == channels;
                        }

                        /// @brief The graph searched.
                        const Graph& graph_;

                        /// @brief The readers of its values.
                        const ValueReaders& readers_;
                };

                /** @brief Returns the concatenation that takes the place of @p sum. */
                [[nodiscard]] Node joined_node(const Graph& graph, const SliceSum& sum)
                {
                    Node node = graph.node(sum.slices.front().padding);
                    node.outputs = graph.node(sum.last).outputs;
                    node.inputs.clear();
                    for (const PaddedSlice& slice : sum.slices)
                        node.inputs.push_back(slice.slice);
                    return node;
                }

                /** @brief Marks each block of zeros that no node left in the graph reads. */
                void mark_unread_zeros(const Graph& graph, const ValueReaders& readers,
                                       std::vector<bool>& needless)
                {
                    for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
                    {
                        if (graph.node(id).op != Ops::K_ZERO.id)
                            continue;

                        const ValueID zeros = graph.node(id).outputs[0];
                        const std::vector<NodeID>& nodes = readers.of(zeros);
                        needless[id] = !readers.is_observed(zeros) && !nodes.empty()
                                    && std::all_of(nodes.begin(), nodes.end(), [&](NodeID reader)
                                                   { return needless[reader]; });
                    }
                }

                /** @brief Returns @p graph with each of @p sums replaced by its concatenation. */
                [[nodiscard]] Graph rewrite(const Graph& graph, const ValueReaders& readers,
                                            const std::vector<SliceSum>& sums)
                {
                    std::vector<bool> needless(graph.node_count(), false);
                    std::vector<std::optional<Node>> replaced(graph.node_count());
                    for (const SliceSum& sum : sums)
                    {
                        for (const NodeID addition : sum.additions)
                            needless[addition] = true;
                        for (const PaddedSlice& slice : sum.slices)
                            needless[slice.padding] = true;
                        needless[sum.last] = false;
                        replaced[sum.last] = joined_node(graph, sum);
                    }
                    mark_unread_zeros(graph, readers, needless);

                    Graph rewritten = graph.without_nodes();
                    for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
                    {
                        if (needless[id])
                            continue;

                        const Node& node =
                            replaced[id].has_value() ? *replaced[id] : graph.node(id);
                        rewritten.add_node(node.op, node.inputs, node.outputs, node.attributes);
                    }

                    return rewritten;
                }
            } // namespace

            std::size_t join_slice_sums(Graph& graph, SushiRuntime::span<const ValueID> observed)
            {
                const ValueReaders readers(graph, observed, "FusionOptions::observed");
                const SliceSumFinder finder(graph, readers);
                std::vector<SliceSum> sums;
                for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
                {
                    if (std::optional<SliceSum> found = finder.find(id))
                        sums.push_back(std::move(*found));
                }

                if (!sums.empty())
                    graph = rewrite(graph, readers, sums);
                return sums.size();
            }
        } // namespace Detail
    } // namespace Graph
} // namespace SushiAI
