/**************************************************************************/
/* detection_loss_graphs.hpp                                              */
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
 * @file detection_loss_graphs.hpp
 * @brief Declares the summed detection losses spelled in primitive operations, and what
 *        evaluates either spelling with its gradient.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/seeded_noise/host_noise.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

namespace SushiAI
{
    namespace Test
    {
        /** @brief Holds a graph of one FLOAT64 variable and the values of its leaves. */
        class LossGraph
        {
            public:
                /** @brief Declares the variable, which holds @p values. */
                LossGraph(Shape shape, std::vector<double> values)
                {
                    variable_ = builder().parameter(shape, "x", DType::Float64);
                    values_.emplace_back(variable_, std::move(values));
                }

                /** @brief Returns a builder over the graph. */
                [[nodiscard]] Graph::GraphBuilder builder() { return Graph::GraphBuilder(graph_); }

                /** @brief Returns the variable. */
                [[nodiscard]] Graph::ValueID variable() const { return variable_; }

                /** @brief Declares a leaf that holds @p values. */
                Graph::ValueID leaf(Shape shape, std::vector<double> values)
                {
                    const Graph::ValueID id = builder().input(shape, "leaf", DType::Float64);
                    values_.emplace_back(id, std::move(values));
                    return id;
                }

                /** @brief Returns the `[1]` sum of the elements of @p x. */
                Graph::Traced sum(const Graph::Traced& x)
                {
                    const std::int64_t count =
                        graph_.value(Graph::Traced(x).value()).shape.num_elements();
                    return builder().sum_along(builder().reshape(x, Shape{count, 1}), Shape{1},
                                               Graph::BroadcastSide::Trailing);
                }

                /**
                 * @brief Runs the graph and the gradient of @p root by the variable.
                 * @return The gradient, then the one element of each of @p observed.
                 */
                std::pair<std::vector<double>, std::vector<double>> run(
                    ExecutionBackend& backend, Graph::ValueID root,
                    const std::vector<Graph::ValueID>& observed)
                {
                    const std::vector<Graph::ValueID> gradients = require_value(
                        Autograd::differentiate(
                            graph_, root,
                            SushiRuntime::span<const Graph::ValueID>(&variable_, 1)));
                    Graph::TensorPool pool(backend.engine());
                    SA_EXPECT_OK(pool.materialise_leaves(graph_));
                    for (const auto& [id, held] : values_)
                        write_tensor(pool.tensor(id), held);
                    const std::unique_ptr<Graph::CompiledStep> step =
                        require_value(Graph::CompiledStep::compile(backend, graph_, pool));
                    SA_EXPECT_OK(step->run());

                    std::vector<double> results;
                    for (const Graph::ValueID id : observed)
                        results.push_back(read_tensor(pool.tensor(id))[0]);
                    return {read_tensor(pool.tensor(gradients[0])), std::move(results)};
                }

            private:
                /// @brief Holds the graph.
                Graph::Graph graph_;

                /// @brief Names the variable.
                Graph::ValueID variable_ = Graph::K_NO_VALUE;

                /// @brief Holds the elements of each leaf.
                std::vector<std::pair<Graph::ValueID, std::vector<double>>> values_;
        };

        /** @brief Emits the box and the distribution sum of the values it is given. */
        using BoxLossEmitter = std::function<Result<Graph::FreeBoxLoss>(
            LossGraph& graph, const Graph::FreeBoxValues& values, std::int64_t bins)>;

        /** @brief Holds the sums of a level and the gradient of `2 * box + 3 * distribution`. */
        struct BoxLossRun
        {
            std::vector<double> gradient; /**< By each value of the port. */
            std::vector<double> sums;     /**< The box sum, then the distribution sum if any. */
        };

        /** @brief Emits FREE_BOX_LOSS. */
        inline Result<Graph::FreeBoxLoss> emit_fused_box_loss(LossGraph& graph,
                                                              const Graph::FreeBoxValues& values,
                                                              std::int64_t)
        {
            return graph.builder().free_box_loss(values);
        }

        /** @brief Emits the sums of FREE_BOX_LOSS in primitive operations, without its mask. */
        inline Result<Graph::FreeBoxLoss> emit_primitive_box_loss(
            LossGraph& graph, const Graph::FreeBoxValues& values, std::int64_t bins)
        {
            using Graph::Traced;
            constexpr double K_EPSILON = 1e-7;
            constexpr double K_ASPECT_FACTOR = 0.40528473456935108578;
            constexpr std::int64_t K_SIDES = 4;

            const Graph::GraphBuilder builder = graph.builder();
            const Shape port = builder.graph().value(values.boxes).shape;
            const Shape rows{port[0] * port[1] * port[2] * K_SIDES, bins};
            const auto part = [&](const Traced& x, std::int64_t at)
            {
                return builder.slice_channels(x, at, 1);
            };
            const auto plus = [&](const Traced& x, double c)
            {
                return builder.add(x, builder.constant_like(x, c));
            };
            const auto square = [&](const Traced& x) { return builder.mul(x, x); };

            Graph::FreeBoxLoss loss;
            Traced distances = values.boxes;
            if (bins > 1)
            {
                std::vector<double> indices(static_cast<std::size_t>(bins));
                for (std::size_t bin = 0; bin < indices.size(); ++bin)
                    indices[bin] = static_cast<double>(bin);
                const Graph::ValueID projection = graph.leaf(Shape{bins, 1}, indices);
                const Traced logs = builder.log_softmax(builder.reshape(values.boxes, rows));
                distances = builder.reshape(builder.matmul(builder.exp(logs), projection),
                                            Shape{port[0], port[1], port[2], K_SIDES});
                SA_TRY_ASSIGN(loss.distribution,
                              builder.scale(graph.sum(builder.mul(
                                                logs, builder.reshape(values.bin_weights, rows))),
                                            -1.0));
            }

            const Traced x1 = builder.sub(part(values.points, 0), part(distances, 0));
            const Traced y1 = builder.sub(part(values.points, 1), part(distances, 1));
            const Traced x2 = builder.add(part(values.points, 0), part(distances, 2));
            const Traced y2 = builder.add(part(values.points, 1), part(distances, 3));
            const Traced tx1 = part(values.targets, 0);
            const Traced ty1 = part(values.targets, 1);
            const Traced tx2 = part(values.targets, 2);
            const Traced ty2 = part(values.targets, 3);
            const Traced zero = builder.constant_like(tx1, 0.0);

            const Traced w = builder.sub(x2, x1);
            const Traced h = plus(builder.sub(y2, y1), K_EPSILON);
            const Traced tw = builder.sub(tx2, tx1);
            const Traced th = plus(builder.sub(ty2, ty1), K_EPSILON);
            const Traced shared = builder.mul(
                builder.maximum(zero, builder.sub(builder.minimum(x2, tx2),
                                                  builder.maximum(x1, tx1))),
                builder.maximum(zero, builder.sub(builder.minimum(y2, ty2),
                                                  builder.maximum(y1, ty1))));
            const Traced covered = plus(
                builder.sub(builder.add(builder.mul(w, h), builder.mul(tw, th)), shared),
                K_EPSILON);
            const Traced iou = builder.div(shared, covered);

            const Traced diagonal = plus(
                builder.add(
                    square(builder.sub(builder.maximum(x2, tx2), builder.minimum(x1, tx1))),
                    square(builder.sub(builder.maximum(y2, ty2), builder.minimum(y1, ty1)))),
                K_EPSILON);
            const Traced shift = builder.scale(
                builder.add(square(builder.sub(builder.add(tx1, tx2), builder.add(x1, x2))),
                            square(builder.sub(builder.add(ty1, ty2), builder.add(y1, y2)))),
                0.25);
            const Traced aspect = builder.scale(
                square(builder.sub(builder.atan(builder.div(tw, th)),
                                   builder.atan(builder.div(w, h)))),
                K_ASPECT_FACTOR);
            const Traced weight = builder.stop_gradient(
                builder.div(aspect, plus(builder.sub(aspect, iou), 1.0 + K_EPSILON)));
            const Traced overlap = builder.sub(
                iou, builder.add(builder.div(shift, diagonal), builder.mul(aspect, weight)));

            const Traced miss = plus(builder.scale(overlap, -1.0), 1.0);
            SA_TRY_ASSIGN(loss.box,
                          graph.sum(builder.mul(builder.mul(miss, values.weight),
                                                part(values.mask, 0))));
            return loss;
        }

        /**
         * @brief Evaluates @p emit over 12 anchors of two images, every third one unassigned and
         *        every fourth one with a target it does not touch.
         */
        inline BoxLossRun evaluate_box_loss(ExecutionBackend& backend, std::int64_t bins,
                                            const BoxLossEmitter& emit)
        {
            constexpr std::int64_t K_IMAGES = 2;
            constexpr std::int64_t K_HEIGHT = 2;
            constexpr std::int64_t K_WIDTH = 3;
            constexpr std::size_t K_ANCHORS = K_IMAGES * K_HEIGHT * K_WIDTH;
            constexpr double K_FAR = 20.0;

            HostNoise noise(7);
            const auto shape = [](std::int64_t channels)
            {
                return Shape{K_IMAGES, K_HEIGHT, K_WIDTH, channels};
            };
            // One bin holds a distance, which stays positive; several hold logits.
            std::vector<double> boxes(K_ANCHORS * 4 * static_cast<std::size_t>(bins));
            for (double& value : boxes)
                value = bins == 1 ? 1.2 + noise.next() : noise.next(3.0);

            std::vector<double> mask;
            std::vector<double> weight;
            std::vector<double> targets;
            std::vector<double> points;
            std::vector<double> bin_weights;
            for (std::size_t anchor = 0; anchor < K_ANCHORS; ++anchor)
            {
                const bool assigned = anchor % 3 != 2;
                const double shift = anchor % 4 == 3 ? K_FAR : 0.0;
                const double x = static_cast<double>(anchor % K_WIDTH) + 0.5;
                const double y = static_cast<double>(anchor / K_WIDTH % K_HEIGHT) + 0.5;
                mask.insert(mask.end(), 4, assigned ? 1.0 : 0.0);
                weight.push_back(0.6 + 0.5 * noise.next());
                points.insert(points.end(), {x, y});
                targets.insert(targets.end(),
                               {x + shift - 1.3 + noise.next(), y - 1.3 + noise.next(),
                                x + shift + 1.3 + noise.next(), y + 1.3 + noise.next()});
                for (std::int64_t bin = 0; bin < 4 * bins; ++bin)
                    bin_weights.push_back(assigned ? 0.5 + 0.5 * noise.next() : 0.0);
            }

            LossGraph graph(shape(4 * bins), boxes);
            Graph::FreeBoxValues values;
            values.boxes = graph.variable();
            values.mask = graph.leaf(shape(4), mask);
            values.weight = graph.leaf(shape(1), weight);
            values.targets = graph.leaf(shape(4), targets);
            values.points = graph.leaf(shape(2), points);
            if (bins > 1)
                values.bin_weights = graph.leaf(shape(4 * bins), bin_weights);

            const Graph::FreeBoxLoss loss = require_value(emit(graph, values, bins));
            const Graph::GraphBuilder builder = graph.builder();
            Graph::Traced root = builder.scale(loss.box, 2.0);
            std::vector<Graph::ValueID> observed = {loss.box};
            if (bins > 1)
            {
                root = builder.add(root, builder.scale(loss.distribution, 3.0));
                observed.push_back(loss.distribution);
            }

            BoxLossRun run;
            std::tie(run.gradient, run.sums) =
                graph.run(backend, Graph::Traced(root).value(), observed);
            return run;
        }

        /**
         * @brief Evaluates the weighted logistic loss of 60 logits.
         * @param fused Whether LOGISTIC_LOSS computes it, or primitive operations.
         * @return The gradient of twice the loss by the logits, then the loss.
         */
        inline std::pair<std::vector<double>, std::vector<double>> evaluate_logistic_loss(
            ExecutionBackend& backend, bool fused)
        {
            const Shape shape{2, 2, 3, 5};
            const std::size_t count = static_cast<std::size_t>(shape.num_elements());
            HostNoise noise(11);
            std::vector<double> logits(count);
            std::vector<double> targets(count);
            std::vector<double> weights(count);
            noise.fill(logits, 6.0);
            noise.fill(targets);
            noise.fill(weights);

            LossGraph graph(shape, logits);
            const Graph::ValueID t = graph.leaf(shape, targets);
            const Graph::ValueID w = graph.leaf(shape, weights);
            const Graph::GraphBuilder builder = graph.builder();
            const Graph::ValueID x = graph.variable();
            const Graph::Traced sum =
                fused ? builder.logistic_loss(x, t, w)
                      : graph.sum(builder.mul(builder.sub(builder.softplus(x), builder.mul(x, t)),
                                              w));
            const Graph::ValueID loss = Graph::Traced(sum).value();
            return graph.run(backend, Graph::Traced(builder.scale(loss, 2.0)).value(), {loss});
        }
    } // namespace Test
} // namespace SushiAI
