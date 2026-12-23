/**************************************************************************/
/* rms_norm.cpp                                                           */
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
 * @file rms_norm.cpp
 * @brief Implements RMSNorm and its node factory.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/rms_norm.hpp>

#include <cstddef>
#include <utility>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/node_attributes.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Names the key that holds a row's epsilon. */
            constexpr std::string_view K_EPSILON_KEY = "rms_epsilon";

            /** @brief Lists every key an "rmsnorm" row accepts. */
            constexpr std::string_view K_RMS_NORM_KEYS[] = {K_EPSILON_KEY};

            /** @brief Returns InvalidDescription unless the extent and the epsilon fit. */
            [[nodiscard]] Status check_description(const RMSNorm& layer)
            {
                SA_FAIL_IF(layer.dim <= 0, StatusCode::InvalidDescription,
                           "RMSNorm needs a positive dim; got {}", layer.dim);
                SA_FAIL_IF(!(layer.epsilon > 0.0), StatusCode::InvalidDescription,
                           "RMSNorm({}) needs a positive epsilon; got {}", layer.dim,
                           layer.epsilon);

                return Status();
            }

            /** @brief Traces the layer over @p x, or returns why it does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_normalised(RMSNorm& layer,
                                                                  const Trace& trace,
                                                                  Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                SA_TRY(check_description(layer));

                // The description is copied; declaring a parameter grows the value table.
                const Shape shape = builder.graph().value(x).shape;
                const DType dtype = builder.graph().value(x).dtype;
                SA_FAIL_IF(shape.rank() < 2 || shape[shape.rank() - 1] != layer.dim,
                           StatusCode::InvalidDescription,
                           "RMSNorm({}) needs a [..., {}] input; got {}", layer.dim, layer.dim,
                           shape.to_string());
                SA_FAIL_IF(!is_real_float(dtype), StatusCode::InvalidDescription,
                           "RMSNorm({}) needs a half, float32 or float64 input; got {}",
                           layer.dim, dtype_name(dtype));

                SA_TRY_ASSIGN(const Graph::ValueID gain,
                              layer.weight.declare(builder, Shape{layer.dim},
                                                   ParameterRole::Scale, layer.dim, layer.dim,
                                                   "weight", dtype));

                const DType working = dtype == DType::Half ? DType::Float32 : dtype;
                const Graph::Traced held = builder.cast(x, working);
                const Shape rows(SushiRuntime::span<const std::int64_t>(
                    shape.data(), static_cast<std::size_t>(shape.rank() - 1)));
                const Graph::Traced mean = builder.scale(
                    builder.sum_along(builder.mul(held, held), rows,
                                      Graph::BroadcastSide::Leading),
                    1.0 / static_cast<double>(layer.dim));
                const Graph::Traced root = builder.sqrt(
                    builder.add(mean, builder.constant_like(mean, layer.epsilon)));
                const Graph::Traced unit =
                    builder.broadcast_div(held, root, Graph::BroadcastSide::Leading);

                SA_TRY_ASSIGN(const Graph::ValueID scaled,
                              builder.broadcast_mul(builder.cast(unit, dtype), gain,
                                                    Graph::BroadcastSide::Trailing));
                return scaled;
            }
        } // namespace

        Graph::ValueID RMSNorm::forward(const Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_normalised(*this, trace, x), x);
        }

        Graph::ValueID RMSNorm::forward_incremental(const Trace& trace, Graph::ValueID x,
                                                    const Shape&) noexcept
        {
            return forward(trace, x);
        }

        Result<Shape> RMSNorm::output_shape(const Shape& input) const noexcept
        {
            return input;
        }

        Result<std::unique_ptr<Node>> make_rms_norm_node(ShapeSpan inputs,
                                                         const Config::Value& attributes,
                                                         std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_RMS_NORM_KEYS),
                                               context));
            SA_FAIL_IF(inputs.size() != 1 || inputs[0].rank() < 1, StatusCode::InvalidDescription,
                       "{} reads one input of rank 1 or more, but it was given {}", context,
                       inputs.size());

            RMSNorm layer{};
            layer.dim = inputs[0][inputs[0].rank() - 1];
            if (attributes.has(K_EPSILON_KEY))
            {
                SA_TRY_ASSIGN(layer.epsilon,
                              Detail::read_real(attributes, K_EPSILON_KEY, context));
            }
            SA_TRY(SA_ANNOTATE(check_description(layer), "{}", context));

            return Detail::wrap_block(std::move(layer), inputs[0]);
        }

    } // namespace NN
} // namespace SushiAI
