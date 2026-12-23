/**************************************************************************/
/* logit_scale.cpp                                                        */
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
 * @file logit_scale.cpp
 * @brief Traces the trainable logit scale and bias and reads their model-file row.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/logit_scale.hpp>

#include <cmath>
#include <cstdint>
#include <string>

#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/traced.hpp>
#include <SushiAI/nn/node_attributes.hpp>
#include <SushiAI/nn/trace.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            constexpr std::string_view K_LOG_SCALE_NAME = "log_scale";

            constexpr std::string_view K_BIAS_NAME = "bias";

            constexpr std::string_view K_INIT_SCALE_KEY = "init_scale";

            constexpr std::string_view K_INIT_BIAS_KEY = "init_bias";

            constexpr std::string_view K_KEYS[] = {K_INIT_SCALE_KEY, K_INIT_BIAS_KEY};

            /** @brief The temperature of 0.07 that CLIP starts from. */
            constexpr double K_DEFAULT_SCALE = 1.0 / 0.07;

            /** @brief Declares a [1] parameter that starts at @p value and does not decay. */
            [[nodiscard]] Result<Graph::ValueID> declare_scalar(Parameter& parameter,
                                                                const Graph::GraphBuilder& builder,
                                                                double value,
                                                                std::string_view name,
                                                                DType dtype) noexcept
            {
                return parameter.declare(builder, Shape{1}, ParameterRole::Scale,
                                         ParameterInit::constant_value(value), 1, 1, name, dtype);
            }

            /** @brief Returns @p scalar, [1], repeated down the [rows, 1] column of @p ones. */
            [[nodiscard]] Graph::Traced column_of(const Graph::GraphBuilder& builder,
                                                  const Graph::Traced& ones,
                                                  const Graph::Traced& scalar) noexcept
            {
                return builder.matmul(ones, builder.reshape(scalar, Shape{1, 1}));
            }
        } // namespace

        LogitScale::LogitScale(double initial_scale, double initial_bias) noexcept
            : initial_scale_(initial_scale), initial_bias_(initial_bias),
              ports_{{std::string(K_LOGIT_SCALE_PORT), Shape{1}},
                     {std::string(K_LOGIT_BIAS_PORT), Shape{1}}}
        {

        }

        Status LogitScale::forward(const Trace& trace, ValueSpan inputs,
                                   std::vector<Graph::ValueID>& outputs)
        {
            SA_TRY(Detail::require_input_count(inputs, 1));
            const Graph::GraphBuilder& builder = trace.builder();
            const std::int64_t rows = builder.graph().value(inputs[0]).shape[0];
            const DType given = builder.graph().value(inputs[0]).dtype;
            const DType dtype = is_real_float(given) ? given : DType::Float32;

            SA_TRY_ASSIGN(const Graph::ValueID log_scale,
                          declare_scalar(log_scale_, builder, std::log(initial_scale_),
                                         K_LOG_SCALE_NAME, dtype));
            SA_TRY_ASSIGN(const Graph::ValueID bias,
                          declare_scalar(bias_, builder, initial_bias_, K_BIAS_NAME, dtype));

            const Graph::Traced ones = builder.constant(Shape{rows, 1}, 1.0, dtype);
            SA_TRY_ASSIGN(const Graph::ValueID scales,
                          column_of(builder, ones, builder.exp(log_scale)));
            SA_TRY_ASSIGN(const Graph::ValueID biases, column_of(builder, ones, bias));

            outputs.push_back(scales);
            outputs.push_back(biases);
            return Status();
        }

        std::size_t LogitScale::input_count() const noexcept
        {
            return 1;
        }

        void LogitScale::walk_state(std::string_view prefix, const StateVisitor& visitor)
        {
            if (log_scale_.declared())
                visitor.parameter(Detail::join(prefix, K_LOG_SCALE_NAME), log_scale_);
            if (bias_.declared())
                visitor.parameter(Detail::join(prefix, K_BIAS_NAME), bias_);
        }

        SushiRuntime::span<const Port> LogitScale::ports() const noexcept
        {
            return SushiRuntime::span<const Port>(ports_, 2);
        }

        Result<std::unique_ptr<Node>> make_logit_scale_node(ShapeSpan inputs,
                                                            const Config::Value& attributes,
                                                            std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_KEYS), context));
            SA_FAIL_IF(inputs.size() != 1, StatusCode::InvalidDescription,
                       "{} reads one input, but it was given {}", context, inputs.size());

            double scale = K_DEFAULT_SCALE;
            if (attributes.has(std::string(K_INIT_SCALE_KEY)))
            {
                SA_TRY_ASSIGN(scale, Detail::read_real(attributes, K_INIT_SCALE_KEY, context));
            }

            double bias = 0.0;
            if (attributes.has(std::string(K_INIT_BIAS_KEY)))
            {
                SA_TRY_ASSIGN(bias, Detail::read_real(attributes, K_INIT_BIAS_KEY, context));
            }

            SA_FAIL_IF(!(scale > 0.0), StatusCode::InvalidDescription,
                       "{} '{}' must be above zero; got {}", context, K_INIT_SCALE_KEY, scale);

            return std::unique_ptr<Node>(new LogitScale(scale, bias));
        }

    } // namespace NN
} // namespace SushiAI
