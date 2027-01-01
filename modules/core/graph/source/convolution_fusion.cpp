/**************************************************************************/
/* convolution_fusion.cpp                                                 */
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
 * @file convolution_fusion.cpp
 * @brief Implements the search for products over the windows of an image, and the rewrite.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/convolution_fusion.hpp>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>

#include "value_readers.hpp"

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief The most elements of an image; a window is found with 32-bit extents. */
            constexpr std::int64_t K_MOST_ELEMENTS = std::int64_t{1} << 30;

            /** @brief The attribute slot of the height of IM2COL's window grid. */
            constexpr std::size_t K_GRID_HEIGHT_SLOT = 8;

            /** @brief The attribute slot of the width of IM2COL's window grid. */
            constexpr std::size_t K_GRID_WIDTH_SLOT = 9;

            /** @brief The slot of a convolution's leaky slope; its result has the grid. */
            constexpr std::size_t K_SLOPE_SLOT = 8;

            /** @brief Names the image behind a matrix whose rows are its windows. */
            struct Windows
            {
                ValueID image = K_NO_VALUE; /**< The NHWC image. */
                Attributes geometry{};      /**< The slots of IM2COL. */
                bool are_pixels = false;    /**< The matrix is the image, one row per pixel. */
            };

            /** @brief Describes one node to write and the nodes it stands for. */
            struct Fused
            {
                Node node;                          /**< The convolution or its gradient. */
                NodeID place = K_NO_NODE;           /**< The last node it stands for. */
                std::vector<NodeID> absorbed;       /**< The nodes before place it stands for. */
                ValueID windows = K_NO_VALUE;       /**< The matrix it no longer reads, if any. */
            };

            /** @brief Finds the convolution each product of one graph computes. */
            class ConvolutionFinder final
            {
                public:
                    /** @brief Borrows the graph and the count of its reads. */
                    ConvolutionFinder(const Graph& graph,
                                      const Detail::ValueReaders& readers) noexcept
                        : graph_(graph), readers_(readers)
                    {

                    }

                    /** @brief Returns the node that stands for the product @p id, or nothing. */
                    [[nodiscard]] std::optional<Fused> find(NodeID id) const
                    {
                        const Node& product = graph_.node(id);
                        if (product.op != Ops::K_MATMUL.id)
                            return std::nullopt;

                        const bool transposes_a = product.attributes.flag(0);
                        const bool transposes_b = product.attributes.flag(1);
                        if (!transposes_a && transposes_b)
                            return forward(id);
                        if (transposes_a && !transposes_b)
                            return weight_gradient(id);
                        if (!transposes_a)
                            return input_gradient(id);

                        return std::nullopt;
                    }

                private:
                    /** @brief Returns the convolution of the windows A with the filters B. */
                    [[nodiscard]] std::optional<Fused> forward(NodeID id) const
                    {
                        const Node& product = graph_.node(id);
                        const std::optional<Windows> windows = windows_of(product.inputs[0]);
                        if (!windows.has_value())
                            return std::nullopt;

                        Fused fused;
                        fused.windows = product.inputs[0];
                        fused.node.op = Ops::K_CONVOLUTION.id;
                        fused.node.inputs = {windows->image, product.inputs[1]};
                        fused.node.attributes = windows->geometry;
                        fused.node.attributes.values[K_GRID_HEIGHT_SLOT] = 0.0;
                        fused.node.attributes.values[K_GRID_WIDTH_SLOT] = 0.0;

                        ValueID rows = product.outputs[0];
                        NodeID next = readers_.sole(rows);
                        fused.absorbed.push_back(id);
                        if (reads_first(next, Ops::K_BIAS_ADD.id, rows))
                        {
                            fused.node.inputs.push_back(graph_.node(next).inputs[1]);
                            fused.absorbed.push_back(next);
                            rows = graph_.node(next).outputs[0];
                            next = readers_.sole(rows);
                        }

                        if (!reads_first(next, Ops::K_RESHAPE.id, rows)
                            || !is_image_of(graph_.node(next).outputs[0], *windows, rows))
                            return std::nullopt;

                        fused.place = next;
                        absorb_activation(fused);
                        fused.node.outputs = {graph_.node(fused.place).outputs[0]};

                        const bool finishes = fused.node.op != Ops::K_CONVOLUTION.id
                                           || fused.node.inputs.size() > 2;
                        if ((windows->are_pixels && !finishes) || !has_fused_type(fused.node))
                            return std::nullopt;

                        return fused;
                    }

                    /** @brief Returns the gradient of the filters: dY^T times the windows B. */
                    [[nodiscard]] std::optional<Fused> weight_gradient(NodeID id) const
                    {
                        const Node& product = graph_.node(id);
                        const std::optional<Windows> windows = windows_of(product.inputs[1]);
                        if (!windows.has_value() || windows->are_pixels)
                            return std::nullopt;

                        Fused fused;
                        fused.place = id;
                        fused.windows = product.inputs[1];
                        fused.node = Node{Ops::K_CONVOLUTION_BACKWARD_WEIGHT.id,
                                          {product.inputs[0], windows->image}, product.outputs,
                                          windows->geometry};
                        return has_fused_type(fused.node) ? std::optional<Fused>(fused)
                                                          : std::nullopt;
                    }

                    /** @brief Returns the gradient of the image: COL2IM of dY times the filters. */
                    [[nodiscard]] std::optional<Fused> input_gradient(NodeID id) const
                    {
                        const Node& product = graph_.node(id);
                        const NodeID next = readers_.sole(product.outputs[0]);
                        if (!reads_first(next, Ops::K_COL2IM.id, product.outputs[0]))
                            return std::nullopt;

                        const Node& scatter = graph_.node(next);
                        if (graph_.value(scatter.outputs[0]).shape.num_elements() > K_MOST_ELEMENTS)
                            return std::nullopt;

                        Fused fused;
                        fused.place = next;
                        fused.absorbed.push_back(id);
                        fused.node = Node{Ops::K_CONVOLUTION_BACKWARD_INPUT.id, product.inputs,
                                          scatter.outputs, scatter.attributes};
                        return has_fused_type(fused.node) ? std::optional<Fused>(fused)
                                                          : std::nullopt;
                    }

                    /** @brief Moves @p fused behind the activation that alone reads it. */
                    void absorb_activation(Fused& fused) const
                    {
                        const ValueID image = graph_.node(fused.place).outputs[0];
                        const NodeID next = readers_.sole(image);
                        if (next == K_NO_NODE)
                            return;

                        const Node& activation = graph_.node(next);
                        if (activation.op == Ops::K_SILU.id)
                        {
                            fused.node.op = Ops::K_CONVOLUTION_SILU.id;
                        }
                        else if (activation.op == Ops::K_MISH.id)
                        {
                            fused.node.op = Ops::K_CONVOLUTION_MISH.id;
                        }
                        else if (activation.op == Ops::K_LEAKY_RELU.id)
                        {
                            fused.node.op = Ops::K_CONVOLUTION_LEAKY_RELU.id;
                            fused.node.attributes.values[K_SLOPE_SLOT] =
                                activation.attributes.get(0);
                        }
                        else
                        {
                            return;
                        }

                        fused.absorbed.push_back(fused.place);
                        fused.place = next;
                    }

                    /** @brief Returns the image @p matrix holds the windows of, or nothing. */
                    [[nodiscard]] std::optional<Windows> windows_of(ValueID matrix) const
                    {
                        const NodeID producer = graph_.value(matrix).producer;
                        if (producer == K_NO_NODE)
                            return std::nullopt;

                        const Node& gather = graph_.node(producer);
                        if (gather.op != Ops::K_IM2COL.id && gather.op != Ops::K_RESHAPE.id)
                            return std::nullopt;

                        const Shape& image = graph_.value(gather.inputs[0]).shape;
                        if (image.rank() != 4 || image.num_elements() > K_MOST_ELEMENTS)
                            return std::nullopt;

                        if (gather.op == Ops::K_IM2COL.id)
                            return Windows{gather.inputs[0], gather.attributes, false};

                        const Shape& rows = graph_.value(matrix).shape;
                        if (rows.rank() != 2 || rows[1] != image[3])
                            return std::nullopt;

                        Windows pixels{gather.inputs[0], Attributes{}, true};
                        for (std::size_t slot = 0; slot < 6; ++slot)
                            pixels.geometry.values[slot] = 1.0;
                        pixels.geometry.values[K_GRID_HEIGHT_SLOT] = static_cast<double>(image[1]);
                        pixels.geometry.values[K_GRID_WIDTH_SLOT] = static_cast<double>(image[2]);
                        return pixels;
                    }

                    /** @brief Tells whether node @p id is an @p op that reads @p value first. */
                    [[nodiscard]] bool reads_first(NodeID id, OpID op, ValueID value) const
                    {
                        return id != K_NO_NODE && graph_.node(id).op == op
                            && graph_.node(id).inputs[0] == value;
                    }

                    /** @brief Tells whether @p image is @p rows laid out on the grid of windows. */
                    [[nodiscard]] bool is_image_of(ValueID image, const Windows& windows,
                                                   ValueID rows) const
                    {
                        const Shape& in = graph_.value(windows.image).shape;
                        const Shape& out = graph_.value(image).shape;
                        const double height = windows.geometry.get(K_GRID_HEIGHT_SLOT);
                        const double width = windows.geometry.get(K_GRID_WIDTH_SLOT);
                        return out.rank() == 4 && out[0] == in[0]
                            && static_cast<double>(out[1]) == height
                            && static_cast<double>(out[2]) == width
                            && out[3] == graph_.value(rows).shape[1];
                    }

                    /** @brief Tells whether @p node is all HALF or all FLOAT32, the types of a
                     *         fused convolution. */
                    [[nodiscard]] bool has_fused_type(const Node& node) const
                    {
                        const DType dtype = graph_.value(node.outputs[0]).dtype;
                        for (const ValueID in : node.inputs)
                        {
                            if (graph_.value(in).dtype != dtype)
                                return false;
                        }

                        return dtype == DType::Half || dtype == DType::Float32;
                    }

                    /// @brief The graph the products are read from.
                    const Graph& graph_;

                    /// @brief The reads of its values.
                    const Detail::ValueReaders& readers_;
            };

            /** @brief Returns, for every node, whether some node of @p fused makes it needless. */
            [[nodiscard]] std::vector<bool> needless_nodes(const Graph& graph,
                                                           const Detail::ValueReaders& readers,
                                                           const std::vector<Fused>& fused)
            {
                std::vector<bool> needless(graph.node_count(), false);
                std::vector<std::size_t> released(graph.value_count(), 0);
                for (const Fused& one : fused)
                {
                    for (const NodeID id : one.absorbed)
                        needless[id] = true;

                    if (one.windows != K_NO_VALUE
                        && ++released[one.windows] == readers.reads(one.windows))
                        needless[graph.value(one.windows).producer] = true;
                }

                return needless;
            }

            /** @brief Returns @p graph with each of @p fused in place of what it stands for. */
            [[nodiscard]] Graph rewrite(const Graph& graph, const std::vector<bool>& needless,
                                        std::vector<Fused> fused)
            {
                std::vector<Fused*> at(graph.node_count(), nullptr);
                for (Fused& one : fused)
                    at[one.place] = &one;

                Graph rewritten = graph.without_nodes();
                for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
                {
                    if (needless[id])
                        continue;

                    const Node& node = at[id] != nullptr ? at[id]->node : graph.node(id);
                    rewritten.add_node(node.op, node.inputs, node.outputs, node.attributes);
                }

                return rewritten;
            }
        } // namespace

        std::size_t fuse_convolutions(Graph& graph,
                                      SushiRuntime::span<const ValueID> observed) noexcept
        {
            const Detail::ValueReaders readers(graph, observed,
                                               "the observed list of fuse_convolutions");
            const ConvolutionFinder finder(graph, readers);
            std::vector<Fused> fused;
            for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
            {
                if (std::optional<Fused> found = finder.find(id))
                    fused.push_back(std::move(*found));
            }

            if (fused.empty())
                return 0;

            const std::size_t written = fused.size();
            const std::vector<bool> needless = needless_nodes(graph, readers, fused);
            graph = rewrite(graph, needless, std::move(fused));
            return written;
        }

    } // namespace Graph
} // namespace SushiAI
