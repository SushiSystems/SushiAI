/**************************************************************************/
/* group_norm.cpp                                                         */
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
 * @file group_norm.cpp
 * @brief Implements GroupNorm and its node factory.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/group_norm.hpp>

#include <array>
#include <utility>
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
            constexpr std::string_view K_EPSILON_KEY = "gn_epsilon";

            /** @brief Names the key that holds a row's group count. */
            constexpr std::string_view K_GROUPS_KEY = "groups";

            /** @brief Lists every key a "groupnorm" row accepts. */
            constexpr std::string_view K_GROUP_NORM_KEYS[] = {K_GROUPS_KEY, K_EPSILON_KEY};

            /** @brief Swaps the position and group axes of a [N, S, G, D] value. */
            constexpr std::array<std::int64_t, 3> K_SWAP_POSITIONS_AND_GROUPS{1, 0, 2};

            /** @brief Returns InvalidDescription unless the extents and the epsilon fit. */
            [[nodiscard]] Status check_description(const GroupNorm& layer)
            {
                SA_FAIL_IF(layer.channels <= 0 || layer.groups <= 0 ||
                               layer.channels % layer.groups != 0,
                           StatusCode::InvalidDescription,
                           "GroupNorm needs groups that divide its channels; got {} groups of {}",
                           layer.groups, layer.channels);
                SA_FAIL_IF(!(layer.epsilon > 0.0), StatusCode::InvalidDescription,
                           "GroupNorm needs a positive epsilon; got {}", layer.epsilon);

                return Status();
            }

            /** @brief Returns @p grouped, [N, G, S, D], with each (N, G) at unit statistics. */
            [[nodiscard]] Graph::Traced normalise_groups(const Graph::GraphBuilder& builder,
                                                         const Graph::Traced& grouped,
                                                         const Shape& groups, std::int64_t count,
                                                         double epsilon) noexcept
            {
                const double share = 1.0 / static_cast<double>(count);
                const Graph::Traced mean = builder.scale(
                    builder.sum_along(grouped, groups, Graph::BroadcastSide::Leading), share);
                const Graph::Traced centred =
                    builder.broadcast_sub(grouped, mean, Graph::BroadcastSide::Leading);
                const Graph::Traced variance = builder.scale(
                    builder.sum_along(builder.mul(centred, centred), groups,
                                      Graph::BroadcastSide::Leading),
                    share);
                const Graph::Traced deviation = builder.sqrt(
                    builder.add(variance, builder.constant_like(variance, epsilon)));

                return builder.broadcast_div(centred, deviation, Graph::BroadcastSide::Leading);
            }

            /** @brief Traces the layer over @p x, or returns why it does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_normalised(GroupNorm& layer,
                                                                  const Trace& trace,
                                                                  Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                SA_TRY(check_description(layer));

                // The description is copied; declaring a parameter grows the value table.
                const Shape shape = builder.graph().value(x).shape;
                const DType dtype = builder.graph().value(x).dtype;
                SA_FAIL_IF(shape.rank() < 2 || shape[shape.rank() - 1] != layer.channels,
                           StatusCode::InvalidDescription,
                           "GroupNorm needs a [..., {}] input; got {}", layer.channels,
                           shape.to_string());
                SA_FAIL_IF(!is_real_float(dtype), StatusCode::InvalidDescription,
                           "GroupNorm needs a half, float32 or float64 input; got {}",
                           dtype_name(dtype));

                const Shape per_channel{layer.channels};
                SA_TRY_ASSIGN(const Graph::ValueID gain,
                              layer.weight.declare(builder, per_channel, ParameterRole::Scale,
                                                   layer.channels, layer.channels, "weight",
                                                   dtype));
                SA_TRY_ASSIGN(const Graph::ValueID shift,
                              layer.bias.declare(builder, per_channel, ParameterRole::Bias,
                                                 layer.channels, layer.channels, "bias", dtype));

                const std::int64_t batch = shape[0];
                const std::int64_t width = layer.channels / layer.groups;
                const std::int64_t positions = shape.num_elements() / (batch * layer.channels);
                const DType working = dtype == DType::Half ? DType::Float32 : dtype;
                const Graph::Traced split = builder.reshape(
                    builder.cast(x, working), Shape{batch, positions, layer.groups, width});
                const Graph::Traced grouped = builder.transpose(split, K_SWAP_POSITIONS_AND_GROUPS);
                const Graph::Traced unit =
                    normalise_groups(builder, grouped, Shape{batch, layer.groups},
                                     positions * width, layer.epsilon);
                const Graph::Traced whole = builder.reshape(
                    builder.transpose(unit, K_SWAP_POSITIONS_AND_GROUPS), shape);
                const Graph::Traced gained = builder.broadcast_mul(
                    builder.cast(whole, dtype), gain, Graph::BroadcastSide::Trailing);

                SA_TRY_ASSIGN(const Graph::ValueID shifted,
                              builder.broadcast_add(gained, shift,
                                                    Graph::BroadcastSide::Trailing));
                return shifted;
            }
        } // namespace

        Graph::ValueID GroupNorm::forward(const Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_normalised(*this, trace, x), x);
        }

        Result<Shape> GroupNorm::output_shape(const Shape& input) const noexcept
        {
            return input;
        }

        Result<std::unique_ptr<Node>> make_group_norm_node(ShapeSpan inputs,
                                                           const Config::Value& attributes,
                                                           std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_GROUP_NORM_KEYS),
                                               context));
            SA_FAIL_IF(inputs.size() != 1 || inputs[0].rank() < 1, StatusCode::InvalidDescription,
                       "{} reads one input of rank 1 or more, but it was given {}", context,
                       inputs.size());

            GroupNorm layer{};
            layer.channels = inputs[0][inputs[0].rank() - 1];
            SA_TRY_ASSIGN(layer.groups,
                          Detail::read_positive_int(attributes, K_GROUPS_KEY, context));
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
