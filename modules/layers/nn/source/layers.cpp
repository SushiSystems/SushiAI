/**************************************************************************/
/* layers.cpp                                                             */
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
 * @file layers.cpp
 * @brief Implements forward tracing logic for core neural network layers.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/layers.hpp>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>

#include "layer_factory.hpp"

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Lists every key a "linear" layer accepts. */
            constexpr std::string_view K_LINEAR_KEYS[] = {"units", "use_bias"};

            /** @brief Returns InvalidDescription unless both feature counts of @p layer are > 0. */
            [[nodiscard]] Status check_features(const Linear& layer) noexcept
            {
                SA_FAIL_IF(layer.in_features <= 0 || layer.out_features <= 0,
                           StatusCode::InvalidDescription,
                           "Linear needs positive feature counts; got in={} out={}",
                           layer.in_features, layer.out_features);

                return Status();
            }

            /** @brief Traces @p layer over @p input, with its adapter if one is attached. */
            [[nodiscard]] Graph::Traced trace_linear(Linear& layer, const Trace& trace,
                                                     const Graph::Traced& input) noexcept
            {
                const Graph::GraphBuilder& builder = trace.builder();
                SA_TRY_ASSIGN(const Graph::ValueID x, input);
                SA_TRY(builder.observe(check_features(layer)));

                const int64_t in = layer.in_features;
                const int64_t out = layer.out_features;
                const Shape& input_shape = builder.graph().value(x).shape;
                SA_REFUSE_IF(builder, input_shape.rank() != 2,
                             "Linear needs a rank-2 input; got {}", input_shape.to_string());
                SA_REFUSE_IF(builder, input_shape[1] != in,
                             "Linear({}, {}) was given an input of {}; its inner extent must "
                             "be {}",
                             in, out, input_shape.to_string(), in);

                const DType dtype = builder.graph().value(x).dtype;

                SA_TRY_ASSIGN(const Graph::ValueID w,
                              layer.weight.declare(builder, Shape{out, in}, ParameterRole::Weight,
                                                   layer.weight_init, in, out, "weight", dtype));

                // X [N, in] against W [out, in] transposed: the flag, never a view.
                const bool replaced = layer.adapter.replaces_output();
                Graph::Traced y = replaced ? Graph::Traced(x) : builder.matmul(x, w, false, true);

                Graph::ValueID b = Graph::K_NO_VALUE;
                if (layer.use_bias)
                {
                    SA_TRY_ASSIGN(b, layer.bias.declare(builder, Shape{out}, ParameterRole::Bias,
                                                        in, out, "bias", dtype));
                    if (!replaced)
                        y = builder.bias_add(y, b);
                }

                if (!layer.adapter.attached())
                    return y;

                Graph::ValueID plain = Graph::K_NO_VALUE;
                if (!replaced)
                {
                    SA_TRY_ASSIGN(plain, y);
                }
                const WeightProjection project = [&builder](Graph::ValueID rows,
                                                            Graph::ValueID weight)
                {
                    return builder.matmul(rows, weight, false, true);
                };
                SA_TRY_ASSIGN(const Graph::ValueID adapted,
                              layer.adapter.apply(trace, AdaptedLayer{x, plain, b, w,
                                                                      layer.weight.layout(),
                                                                      project}));
                return adapted;
            }
        } // namespace

        Graph::Traced Linear::forward(const Graph::GraphBuilder& builder,
                                      const Graph::Traced& input) noexcept
        {
            return trace_linear(*this, Trace::evaluation(builder), input);
        }

        Graph::ValueID Linear::forward(const Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_linear(*this, trace, x), x);
        }

        Result<Shape> Linear::output_shape(const Shape& input) const noexcept
        {
            SA_TRY(check_features(*this));
            SA_FAIL_IF(input.rank() != 1 || input[0] != in_features, StatusCode::InvalidDescription,
                       "Linear({}, {}) was given a per-sample shape of {}; it needs [{}]",
                       in_features, out_features, input.to_string(), in_features);

            return Shape{out_features};
        }

        Result<std::unique_ptr<Layer>> make_linear(const Shape& input,
                                                   const Config::Value& attributes,
                                                   std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, K_LINEAR_KEYS));

            SA_FAIL_IF(input.rank() != 1, StatusCode::InvalidDescription,
                       "{} was given a per-sample input of {}, but a linear layer needs a "
                       "rank-1 [features] input; put a 'flatten' layer before it",
                       context, input.to_string());

            const Config::SectionReader reader(attributes, context);
            std::int64_t units = 0;
            bool use_bias = true;
            SA_TRY(reader.require("units"));
            SA_TRY(reader.read_positive("units", units));
            SA_TRY(reader.read_optional("use_bias", use_bias));

            return Detail::adapt_layer(Linear{input[0], units, use_bias}, input, context);
        }

        Result<std::unique_ptr<Layer>> make_gelu(const Shape& input,
                                                 const Config::Value& attributes,
                                                 std::string_view context) noexcept
        {
            return Detail::make_keyless_layer<GELU>(input, attributes, context);
        }

        Result<std::unique_ptr<Layer>> make_relu(const Shape& input,
                                                 const Config::Value& attributes,
                                                 std::string_view context) noexcept
        {
            return Detail::make_keyless_layer<ReLU>(input, attributes, context);
        }

        Result<std::unique_ptr<Layer>> make_tanh(const Shape& input,
                                                 const Config::Value& attributes,
                                                 std::string_view context) noexcept
        {
            return Detail::make_keyless_layer<Tanh>(input, attributes, context);
        }

        Result<std::unique_ptr<Layer>> make_sigmoid(const Shape& input,
                                                    const Config::Value& attributes,
                                                    std::string_view context) noexcept
        {
            return Detail::make_keyless_layer<Sigmoid>(input, attributes, context);
        }

    } // namespace NN
} // namespace SushiAI
