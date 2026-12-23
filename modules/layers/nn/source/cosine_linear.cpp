/**************************************************************************/
/* cosine_linear.cpp                                                      */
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
 * @file cosine_linear.cpp
 * @brief Implements CosineLinear over normalised rows of the input and of the prototypes.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/cosine_linear.hpp>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/unit_rows.hpp>

#include "layer_factory.hpp"

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Lists every key a "cosine_linear" layer accepts. */
            constexpr std::string_view K_COSINE_LINEAR_KEYS[] = {"units"};

            /** @brief Returns InvalidDescription unless both feature counts are above zero. */
            [[nodiscard]] Status check_features(const CosineLinear& layer) noexcept
            {
                SA_FAIL_IF(layer.in_features <= 0 || layer.out_features <= 0,
                           StatusCode::InvalidDescription,
                           "CosineLinear needs positive feature counts; got in={} out={}",
                           layer.in_features, layer.out_features);

                return Status();
            }
        } // namespace

        Graph::Traced CosineLinear::forward(const Graph::GraphBuilder& builder,
                                            const Graph::Traced& input) noexcept
        {
            SA_TRY_ASSIGN(const Graph::ValueID x, input);
            SA_TRY(builder.observe(check_features(*this)));

            // By value: every emission below can reallocate the value vector.
            const Shape shape = builder.graph().value(x).shape;
            const DType dtype = builder.graph().value(x).dtype;
            SA_REFUSE_IF(builder, shape.rank() != 2 || shape[1] != in_features,
                         "CosineLinear({}, {}) was given an input of {}; it needs [N, {}]",
                         in_features, out_features, shape.to_string(), in_features);

            SA_TRY_ASSIGN(const Graph::ValueID prototypes,
                          weight.declare(builder, Shape{out_features, in_features},
                                         ParameterRole::Weight, ParameterInit::fan_scaled(),
                                         in_features, out_features, "weight", dtype));

            return builder.matmul(unit_rows(builder, x, shape[0]),
                                  unit_rows(builder, prototypes, out_features), false, true);
        }

        Result<Shape> CosineLinear::output_shape(const Shape& input) const noexcept
        {
            SA_TRY(check_features(*this));
            SA_FAIL_IF(input.rank() != 1 || input[0] != in_features, StatusCode::InvalidDescription,
                       "CosineLinear({}, {}) was given a per-sample shape of {}; it needs [{}]",
                       in_features, out_features, input.to_string(), in_features);

            return Shape{out_features};
        }

        Result<std::unique_ptr<Layer>> make_cosine_linear(const Shape& input,
                                                          const Config::Value& attributes,
                                                          std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, K_COSINE_LINEAR_KEYS));

            SA_FAIL_IF(input.rank() != 1, StatusCode::InvalidDescription,
                       "{} was given a per-sample input of {}, but a cosine_linear layer needs a "
                       "rank-1 [features] input; put a 'flatten' layer before it",
                       context, input.to_string());

            const Config::SectionReader reader(attributes, context);
            std::int64_t units = 0;
            SA_TRY(reader.require("units"));
            SA_TRY(reader.read_positive("units", units));

            return Detail::adapt_layer(CosineLinear{input[0], units}, input, context);
        }

    } // namespace NN
} // namespace SushiAI
