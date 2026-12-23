/**************************************************************************/
/* global_avg_pool.cpp                                                    */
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
 * @file global_avg_pool.cpp
 * @brief Implements the tracing and shape inference of the global average pooling layer.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/global_avg_pool.hpp>

#include <SushiAI/failure/status.hpp>

#include "layer_factory.hpp"

namespace SushiAI
{
    namespace NN
    {
        Graph::Traced GlobalAvgPool::forward(const Graph::GraphBuilder& builder,
                                             const Graph::Traced& input) const noexcept
        {
            SA_TRY_ASSIGN(const Graph::ValueID x, input);

            const Shape& image = builder.graph().value(x).shape;
            SA_REFUSE_IF(builder, image.rank() != 4,
                         "GlobalAvgPool needs a rank-4 [N, H, W, C] input; got {}",
                         image.to_string());

            return builder.spatial_mean(x);
        }

        Result<Shape> GlobalAvgPool::output_shape(const Shape& input) const noexcept
        {
            SA_FAIL_IF(input.rank() != 3, StatusCode::InvalidDescription,
                       "GlobalAvgPool needs a per-sample shape of [H, W, C]; got {}",
                       input.to_string());

            return Shape{input[2]};
        }

        Result<std::unique_ptr<Layer>> make_global_avgpool(const Shape& input,
                                                           const Config::Value& attributes,
                                                           std::string_view context) noexcept
        {
            return Detail::make_keyless_layer<GlobalAvgPool>(input, attributes, context);
        }

    } // namespace NN
} // namespace SushiAI
