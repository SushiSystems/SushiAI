/**************************************************************************/
/* gated_feed_forward.cpp                                                 */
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
 * @file gated_feed_forward.cpp
 * @brief Implements GatedFeedForward and its node factory.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/gated_feed_forward.hpp>

#include <string>
#include <utility>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/node_attributes.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Names the key that holds the width between the layers. */
            constexpr std::string_view K_HIDDEN_KEY = "hidden";

            /** @brief Names the key that holds the gate's activation. */
            constexpr std::string_view K_ACTIVATION_KEY = "activation";

            /** @brief Names the key that keeps or drops the biases. */
            constexpr std::string_view K_USE_BIAS_KEY = "use_bias";

            /** @brief Lists every key a "gated_ffn" row accepts. */
            constexpr std::string_view K_GATED_KEYS[] = {K_HIDDEN_KEY, K_ACTIVATION_KEY,
                                                         K_USE_BIAS_KEY};

            /** @brief Traces the block over @p x, or returns why it does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_gated(GatedFeedForward& block,
                                                             const Trace& trace,
                                                             Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();

                // The shape is held by value; declaring a parameter grows the value table.
                const Shape shape = builder.graph().value(x).shape;
                SA_FAIL_IF(block.dim <= 0 || block.hidden <= 0 || shape.rank() < 2 ||
                               shape[shape.rank() - 1] != block.dim,
                           StatusCode::InvalidDescription,
                           "GatedFeedForward({}, {}) needs a [..., {}] input; got {}", block.dim,
                           block.hidden, block.dim, shape.to_string());

                const std::int64_t rows = shape.num_elements() / block.dim;
                SA_TRY_ASSIGN(const Graph::ValueID flat,
                              builder.reshape(x, Shape{rows, block.dim}));
                const Graph::ValueID gated = trace_layer(block.gate, trace, flat);
                const Graph::ValueID raised = trace_layer(block.up, trace, flat);
                SA_TRY(trace.status());
                const Graph::Traced active = block.activation == GateActivation::SiLU
                                                 ? builder.silu(gated)
                                                 : builder.gelu(gated);
                SA_TRY_ASSIGN(const Graph::ValueID product, builder.mul(active, raised));
                const Graph::ValueID lowered = trace_layer(block.down, trace, product);
                SA_TRY(trace.status());
                SA_TRY_ASSIGN(const Graph::ValueID shaped, builder.reshape(lowered, shape));

                return shaped;
            }
        } // namespace

        GatedFeedForward::GatedFeedForward(std::int64_t dim_in, std::int64_t hidden_in,
                                           bool use_bias) noexcept
            : dim(dim_in), hidden(hidden_in), gate{dim_in, hidden_in, use_bias},
              up{dim_in, hidden_in, use_bias}, down{hidden_in, dim_in, use_bias}
        {

        }

        Graph::ValueID GatedFeedForward::forward(const Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_gated(*this, trace, x), x);
        }

        Result<Shape> GatedFeedForward::output_shape(const Shape& input) const noexcept
        {
            return input;
        }

        Result<std::unique_ptr<Node>> make_gated_feed_forward_node(
            ShapeSpan inputs, const Config::Value& attributes, std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_GATED_KEYS),
                                               context));
            SA_FAIL_IF(inputs.size() != 1 || inputs[0].rank() < 1, StatusCode::InvalidDescription,
                       "{} reads one input of rank 1 or more, but it was given {}", context,
                       inputs.size());

            const Shape input = inputs[0];
            SA_TRY_ASSIGN(const std::int64_t hidden,
                          Detail::read_positive_int(attributes, K_HIDDEN_KEY, context));
            SA_TRY_ASSIGN(const bool use_bias,
                          Detail::read_bool_or(attributes, K_USE_BIAS_KEY, context, true));
            GatedFeedForward block(input[input.rank() - 1], hidden, use_bias);
            if (attributes.has(K_ACTIVATION_KEY))
            {
                SA_TRY_ASSIGN(const Config::Value& stated,
                              attributes.at(K_ACTIVATION_KEY, context));
                SA_TRY_ASSIGN(const std::string name, stated.as_string(context));
                SA_FAIL_IF(name != "silu" && name != "gelu", StatusCode::InvalidDescription,
                           "{} '{}' is \"silu\" or \"gelu\"; got \"{}\"", context,
                           K_ACTIVATION_KEY, name);
                block.activation = name == "gelu" ? GateActivation::GELU : GateActivation::SiLU;
            }

            return Detail::wrap_block(std::move(block), input);
        }

    } // namespace NN
} // namespace SushiAI
