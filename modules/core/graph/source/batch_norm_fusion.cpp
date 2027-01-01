/**************************************************************************/
/* batch_norm_fusion.cpp                                                  */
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
 * @file batch_norm_fusion.cpp
 * @brief Implements the search for batch normalisations behind an activation, and the rewrite.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/batch_norm_fusion.hpp>

#include <optional>
#include <utility>
#include <vector>
#include <SushiAI/ops/ops.hpp>

#include "value_readers.hpp"

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Holds the slot of the slope of a leaky ReLU behind a batch normalisation. */
            constexpr std::size_t K_NORM_SLOPE_SLOT = 1;

            /** @brief Names the nodes one activation is fused into. */
            struct ActivationFusion
            {
                OpID forward;                /**< The activation. */
                OpID backward;               /**< Its gradient. */
                OpID fused_forward;          /**< The batch normalisation with it. */
                OpID fused_backward;         /**< The gradient of both. */
                bool gradient_reads_result;  /**< Its gradient reads its result, not its input. */
            };

            /** @brief Lists the activations a batch normalisation takes in. */
            constexpr ActivationFusion K_ACTIVATIONS[] = {
                {Ops::K_SILU.id, Ops::K_SILU_BACKWARD.id, Ops::K_BATCHNORM2D_SILU.id,
                 Ops::K_BATCHNORM2D_SILU_BACKWARD.id, false},
                {Ops::K_MISH.id, Ops::K_MISH_BACKWARD.id, Ops::K_BATCHNORM2D_MISH.id,
                 Ops::K_BATCHNORM2D_MISH_BACKWARD.id, false},
                {Ops::K_LEAKY_RELU.id, Ops::K_LEAKY_RELU_BACKWARD.id,
                 Ops::K_BATCHNORM2D_LEAKY_RELU.id, Ops::K_BATCHNORM2D_LEAKY_RELU_BACKWARD.id,
                 true},
            };

            /** @brief Names the nodes of one batch normalisation, its activation and gradients. */
            struct Match
            {
                const ActivationFusion* fusion = nullptr; /**< The row of the activation. */
                NodeID norm = K_NO_NODE;                  /**< The batch normalisation. */
                NodeID activation = K_NO_NODE;            /**< What reads its image. */
                NodeID activation_backward = K_NO_NODE;   /**< The activation's gradient. */
                NodeID norm_backward = K_NO_NODE;         /**< The normalisation's gradient. */
            };

            /** @brief Finds the activation behind each batch normalisation of one graph. */
            class ActivationFinder final
            {
                public:
                    /** @brief Borrows the graph and the readers of its values. */
                    ActivationFinder(const Graph& graph,
                                     const Detail::ValueReaders& readers) noexcept
                        : graph_(graph), readers_(readers)
                    {

                    }

                    /** @brief Returns the nodes to fuse with node @p id, or nothing. */
                    [[nodiscard]] std::optional<Match> find(NodeID id) const
                    {
                        if (graph_.node(id).op != Ops::K_BATCHNORM2D.id)
                            return std::nullopt;

                        const ValueID image = graph_.node(id).outputs[0];
                        const std::vector<NodeID>& readers = readers_.of(image);
                        if (readers_.is_observed(image) || readers.empty())
                            return std::nullopt;

                        Match match;
                        match.norm = id;
                        match.activation = readers.front();
                        match.fusion = fusion_of(graph_.node(match.activation).op);
                        if (match.fusion == nullptr)
                            return std::nullopt;

                        find_gradients(match);
                        const bool gradient_reads_image =
                            match.norm_backward != K_NO_NODE
                            && !match.fusion->gradient_reads_result;
                        if (readers.size() != (gradient_reads_image ? 2u : 1u))
                            return std::nullopt;

                        return match;
                    }

                private:
                    /** @brief Returns the row of the activation @p op, or null. */
                    [[nodiscard]] static const ActivationFusion* fusion_of(OpID op) noexcept
                    {
                        for (const ActivationFusion& row : K_ACTIVATIONS)
                        {
                            if (row.forward == op)
                                return &row;
                        }
                        return nullptr;
                    }

                    /**
                     * @brief Names the two gradients in @p match, when the first feeds the second
                     *        alone and the second belongs to the same batch normalisation.
                     */
                    void find_gradients(Match& match) const
                    {
                        const Node& activation = graph_.node(match.activation);
                        const ValueID primal = match.fusion->gradient_reads_result
                                                 ? activation.outputs[0]
                                                 : activation.inputs[0];
                        for (const NodeID reader : readers_.of(primal))
                        {
                            const Node& gradient = graph_.node(reader);
                            if (gradient.op != match.fusion->backward
                                || gradient.inputs[1] != primal)
                                continue;

                            const NodeID next = readers_.sole(gradient.outputs[0]);
                            if (next == K_NO_NODE || !is_gradient_of(match.norm, next)
                                || graph_.node(next).inputs[0] != gradient.outputs[0])
                                continue;

                            match.activation_backward = reader;
                            match.norm_backward = next;
                            return;
                        }
                    }

                    /** @brief Tells whether @p id is the gradient of the normalisation @p norm. */
                    [[nodiscard]] bool is_gradient_of(NodeID norm, NodeID id) const
                    {
                        const Node& forward = graph_.node(norm);
                        const Node& backward = graph_.node(id);
                        return backward.op == Ops::K_BATCHNORM2D_BACKWARD.id
                            && backward.inputs[1] == forward.inputs[0]
                            && backward.inputs[2] == forward.inputs[1]
                            && backward.inputs[3] == forward.outputs[1]
                            && backward.inputs[4] == forward.outputs[2];
                    }

                    /// @brief The graph searched.
                    const Graph& graph_;

                    /// @brief The readers of its values.
                    const Detail::ValueReaders& readers_;
            };

            /** @brief Returns the batch normalisation of @p match with the activation in it. */
            [[nodiscard]] Node forward_node(const Graph& graph, const Match& match)
            {
                const Node& activation = graph.node(match.activation);
                Node node = graph.node(match.norm);
                node.op = match.fusion->fused_forward;
                node.outputs[0] = activation.outputs[0];
                node.attributes.values[K_NORM_SLOPE_SLOT] = activation.attributes.get(0);
                return node;
            }

            /** @brief Returns the gradient of forward_node(), in place of the two of @p match. */
            [[nodiscard]] Node backward_node(const Graph& graph, const Match& match)
            {
                const Node& forward = graph.node(match.norm);
                Node node = graph.node(match.norm_backward);
                node.op = match.fusion->fused_backward;
                node.inputs = {graph.node(match.activation_backward).inputs[0],
                               forward.inputs[0],
                               forward.inputs[1],
                               forward.inputs[2],
                               forward.outputs[1],
                               forward.outputs[2]};
                node.attributes.values[K_NORM_SLOPE_SLOT] =
                    graph.node(match.activation).attributes.get(0);
                return node;
            }

            /** @brief Returns @p graph with the nodes of each of @p matches fused. */
            [[nodiscard]] Graph rewrite(const Graph& graph, const std::vector<Match>& matches)
            {
                std::vector<bool> needless(graph.node_count(), false);
                std::vector<std::optional<Node>> replaced(graph.node_count());
                for (const Match& match : matches)
                {
                    needless[match.activation] = true;
                    replaced[match.norm] = forward_node(graph, match);
                    if (match.norm_backward == K_NO_NODE)
                        continue;

                    needless[match.activation_backward] = true;
                    replaced[match.norm_backward] = backward_node(graph, match);
                }

                Graph rewritten = graph.without_nodes();
                for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
                {
                    if (needless[id])
                        continue;

                    const Node& node = replaced[id].has_value() ? *replaced[id] : graph.node(id);
                    rewritten.add_node(node.op, node.inputs, node.outputs, node.attributes);
                }

                return rewritten;
            }
        } // namespace

        std::size_t fuse_batch_norms(Graph& graph,
                                     SushiRuntime::span<const ValueID> observed) noexcept
        {
            const Detail::ValueReaders readers(graph, observed,
                                               "the observed list of fuse_batch_norms");
            const ActivationFinder finder(graph, readers);
            std::vector<Match> matches;
            for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
            {
                if (std::optional<Match> found = finder.find(id))
                    matches.push_back(*found);
            }

            if (!matches.empty())
                graph = rewrite(graph, matches);
            return matches.size();
        }

    } // namespace Graph
} // namespace SushiAI
