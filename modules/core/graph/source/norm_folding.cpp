/**************************************************************************/
/* norm_folding.cpp                                                       */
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
 * @file norm_folding.cpp
 * @brief Implements the search for a convolution and its normalisation, and the rewrite.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/norm_folding.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/state_id.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief The name the sum of a product and its folded shift carries. */
            constexpr const char* K_FOLDED_NAME = "norm_folded";

            /** @brief Names the nodes and the leaves of one pair the pass folds. */
            struct Match
            {
                NodeID product = K_NO_NODE;    /**< The MATMUL of the columns and the filters. */
                NodeID image = K_NO_NODE;      /**< The RESHAPE of the product to an image. */
                NodeID statistics = K_NO_NODE; /**< The BATCHNORM_FOLD. */
                NodeID affine = K_NO_NODE;     /**< The CHANNEL_AFFINE. */
                ValueID shift = K_NO_VALUE;    /**< The leaf of beta. */
                NormFold fold;                 /**< The state the fold is applied to. */
            };

            /** @brief Finds the pairs of one graph a fold leaves every other reader of intact. */
            class PairFinder final
            {
                public:
                    /** @brief Counts the readers of every value; @p observed counts as one. */
                    PairFinder(const Graph& graph, SushiRuntime::span<const ValueID> observed)
                        : graph_(graph), readers_(graph.value_count(), 0)
                    {
                        for (const Node& node : graph.nodes())
                        {
                            for (const ValueID in : node.inputs)
                                ++readers_[in];
                        }

                        for (const ValueID value : observed)
                        {
                            SA_FATAL_IF(value >= graph.value_count(),
                                        "fold_batch_norms was given the observed value {}, which "
                                        "this graph does not have",
                                        value);
                            ++readers_[value];
                        }
                    }

                    /** @brief Returns the pair that ends in @p affine, or nothing. */
                    [[nodiscard]] std::optional<Match> find(NodeID affine) const
                    {
                        const Node& scaled = graph_.node(affine);
                        if (scaled.op != Ops::K_CHANNEL_AFFINE.id)
                            return std::nullopt;

                        Match match;
                        match.affine = affine;
                        match.image = sole_producer(scaled.inputs[0], Ops::K_RESHAPE.id);
                        match.statistics =
                            sole_producer(scaled.inputs[1], Ops::K_BATCHNORM_FOLD.id);
                        if (match.image == K_NO_NODE || match.statistics == K_NO_NODE)
                            return std::nullopt;

                        const Node& statistics = graph_.node(match.statistics);
                        if (statistics.outputs[0] != scaled.inputs[1]
                            || statistics.outputs[1] != scaled.inputs[2]
                            || readers_[scaled.inputs[2]] != 1)
                            return std::nullopt;

                        match.product =
                            sole_producer(graph_.node(match.image).inputs[0], Ops::K_MATMUL.id);
                        if (match.product == K_NO_NODE)
                            return std::nullopt;

                        const Node& product = graph_.node(match.product);
                        if (product.attributes.flag(0) || !product.attributes.flag(1))
                            return std::nullopt;

                        const NodeID rows = sole_producer(product.inputs[1], Ops::K_RESHAPE.id);
                        if (rows == K_NO_NODE)
                            return std::nullopt;

                        const ValueID filters = graph_.node(rows).inputs[0];
                        match.shift = statistics.inputs[1];
                        match.fold = NormFold{state_of(filters), state_of(statistics.inputs[0]),
                                              state_of(match.shift),
                                              state_of(statistics.inputs[2]),
                                              state_of(statistics.inputs[3]),
                                              statistics.attributes.get(0)};
                        if (readers_[filters] != 1 || readers_[match.shift] != 1
                            || !names_every_state(match.fold) || !keeps_channels(match))
                            return std::nullopt;

                        return match;
                    }

                private:
                    /** @brief Returns the node of @p op that writes @p value for one reader. */
                    [[nodiscard]] NodeID sole_producer(ValueID value, OpID op) const
                    {
                        const NodeID producer = graph_.value(value).producer;
                        if (producer == K_NO_NODE || graph_.node(producer).op != op
                            || readers_[value] != 1)
                            return K_NO_NODE;

                        return producer;
                    }

                    /** @brief Returns the state the leaf @p value stands for, or K_NO_STATE. */
                    [[nodiscard]] StateID state_of(ValueID value) const
                    {
                        for (const std::pair<StateID, ValueID>& bound : graph_.state_leaves())
                        {
                            if (bound.second == value)
                                return bound.first;
                        }

                        return K_NO_STATE;
                    }

                    /** @brief Tells whether every tensor of @p fold is a state of the model. */
                    [[nodiscard]] static bool names_every_state(const NormFold& fold)
                    {
                        return fold.weight != K_NO_STATE && fold.scale != K_NO_STATE
                            && fold.shift != K_NO_STATE && fold.mean != K_NO_STATE
                            && fold.variance != K_NO_STATE;
                    }

                    /** @brief Tells whether the image's channels are the product's columns. */
                    [[nodiscard]] bool keeps_channels(const Match& match) const
                    {
                        const Shape& rows =
                            graph_.value(graph_.node(match.product).outputs[0]).shape;
                        const Shape& image =
                            graph_.value(graph_.node(match.image).outputs[0]).shape;
                        return rows.rank() == 2 && image[image.rank() - 1] == rows[1];
                    }

                    /// @brief The graph the pairs are found in.
                    const Graph& graph_;

                    /// @brief How many reads each value has.
                    std::vector<std::uint32_t> readers_;
            };

            /** @brief States what the rewrite does with one node. */
            enum class Rewrite : std::uint8_t
            {
                Keep,   /**< The node is copied. */
                Drop,   /**< The node is left out. */
                Finish, /**< The shift is added to the product and the sum reshaped instead. */
            };

            /** @brief Returns the rewrite of every node of @p graph under @p matches. */
            [[nodiscard]] std::vector<Rewrite> plan_rewrites(const Graph& graph,
                                                             const std::vector<Match>& matches)
            {
                std::vector<Rewrite> rewrites(graph.node_count(), Rewrite::Keep);
                for (const Match& match : matches)
                {
                    rewrites[match.image] = Rewrite::Drop;
                    rewrites[match.statistics] = Rewrite::Drop;
                    rewrites[match.affine] = Rewrite::Finish;
                }

                return rewrites;
            }

            /**
             * @brief Adds to @p rewritten the shift of one pair and the reshape that writes the
             *        normalised image.
             * @pre @p rewritten holds the product and the leaf of the shift.
             */
            void finish(Graph& rewritten, const Graph& graph, const Match& match)
            {
                const ValueID rows = graph.node(match.product).outputs[0];
                const Value described = graph.value(rows);
                const ValueID sum = GraphBuilder(rewritten).declare_like(
                    rows, described.shape, described.dtype, Lifetime::Activation, K_FOLDED_NAME);
                rewritten.add_node(Ops::K_BIAS_ADD.id, {rows, match.shift}, {sum});
                rewritten.add_node(Ops::K_RESHAPE.id, {sum}, graph.node(match.affine).outputs,
                                   graph.node(match.image).attributes);
            }

            /**
             * @brief Returns @p graph with every pair of @p matches rewritten.
             * @param matches In the order of their normalisations.
             */
            [[nodiscard]] Graph rewrite(const Graph& graph, const std::vector<Match>& matches)
            {
                const std::vector<Rewrite> rewrites = plan_rewrites(graph, matches);

                Graph rewritten = graph.without_nodes();
                std::size_t next = 0;
                for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
                {
                    const Node& node = graph.node(id);
                    switch (rewrites[id])
                    {
                        case Rewrite::Drop:
                            break;

                        case Rewrite::Keep:
                            rewritten.add_node(node.op, node.inputs, node.outputs,
                                               node.attributes);
                            break;

                        case Rewrite::Finish:
                            // The normalisation stands after the leaf of its shift.
                            finish(rewritten, graph, matches[next++]);
                            break;
                    }
                }

                return rewritten;
            }
        } // namespace

        std::vector<NormFold> fold_batch_norms(
            Graph& graph, SushiRuntime::span<const ValueID> observed) noexcept
        {
            const PairFinder finder(graph, observed);
            std::vector<Match> matches;
            std::vector<NormFold> folds;
            for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
            {
                const std::optional<Match> match = finder.find(id);
                if (!match.has_value())
                    continue;

                matches.push_back(*match);
                folds.push_back(match->fold);
            }

            if (!matches.empty())
                graph = rewrite(graph, matches);

            return folds;
        }

    } // namespace Graph
} // namespace SushiAI
