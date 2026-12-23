/**************************************************************************/
/* token_norm.cpp                                                         */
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
 * @file token_norm.cpp
 * @brief Implements TokenNorm's construction, trace and shape rule.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/token_norm.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        TokenNorm::TokenNorm(std::int64_t dim, TokenNormKind kind_stated, double epsilon) noexcept
            : kind(kind_stated)
        {
            layer.dim = dim;
            layer.epsilon = epsilon;
            rms.dim = dim;
            rms.epsilon = epsilon;
        }

        Graph::ValueID TokenNorm::forward(const NN::Trace& trace, Graph::ValueID x) noexcept
        {
            if (kind == TokenNormKind::Rms)
                return NN::trace_layer(rms, trace, x);

            return NN::trace_layer(layer, trace, x);
        }

        Result<Shape> TokenNorm::output_shape(const Shape& input) const noexcept
        {
            return input;
        }
    } // namespace Vision::Blocks
} // namespace SushiAI
