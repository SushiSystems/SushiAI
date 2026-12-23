/**************************************************************************/
/* layer_scale.cpp                                                        */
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
 * @file layer_scale.cpp
 * @brief Implements LayerScale and its node factory.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/layer_scale.hpp>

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
            /** @brief Names the key that holds a row's starting gain. */
            constexpr std::string_view K_INIT_KEY = "init_value";

            /** @brief Lists every key a "layerscale" row accepts. */
            constexpr std::string_view K_LAYER_SCALE_KEYS[] = {K_INIT_KEY};

            /** @brief Traces the layer over @p x, or returns why it does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_scaled(LayerScale& layer,
                                                              const Trace& trace,
                                                              Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();

                // The description is copied; declaring a parameter grows the value table.
                const Shape shape = builder.graph().value(x).shape;
                const DType dtype = builder.graph().value(x).dtype;
                SA_FAIL_IF(layer.dim <= 0 || shape.rank() < 2 ||
                               shape[shape.rank() - 1] != layer.dim,
                           StatusCode::InvalidDescription,
                           "LayerScale({}) needs a [..., {}] input; got {}", layer.dim,
                           layer.dim, shape.to_string());

                SA_TRY_ASSIGN(const Graph::ValueID gain,
                              layer.weight.declare(
                                  builder, Shape{layer.dim}, ParameterRole::Scale,
                                  ParameterInit::constant_value(layer.init_value), layer.dim,
                                  layer.dim, "weight", dtype));

                SA_TRY_ASSIGN(const Graph::ValueID scaled,
                              builder.broadcast_mul(x, gain, Graph::BroadcastSide::Trailing));
                return scaled;
            }
        } // namespace

        Graph::ValueID LayerScale::forward(const Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_scaled(*this, trace, x), x);
        }

        Result<Shape> LayerScale::output_shape(const Shape& input) const noexcept
        {
            return input;
        }

        Result<std::unique_ptr<Node>> make_layer_scale_node(ShapeSpan inputs,
                                                            const Config::Value& attributes,
                                                            std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_LAYER_SCALE_KEYS),
                                               context));
            SA_FAIL_IF(inputs.size() != 1 || inputs[0].rank() < 1, StatusCode::InvalidDescription,
                       "{} reads one input of rank 1 or more, but it was given {}", context,
                       inputs.size());

            LayerScale layer{};
            layer.dim = inputs[0][inputs[0].rank() - 1];
            if (attributes.has(K_INIT_KEY))
            {
                SA_TRY_ASSIGN(layer.init_value,
                              Detail::read_real(attributes, K_INIT_KEY, context));
            }

            return Detail::wrap_block(std::move(layer), inputs[0]);
        }

    } // namespace NN
} // namespace SushiAI
