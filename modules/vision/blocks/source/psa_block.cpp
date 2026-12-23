/**************************************************************************/
/* psa_block.cpp                                                          */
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
 * @file psa_block.cpp
 * @brief Implements PSABlock's constructor, its trace and its shape rule.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/psa_block.hpp>

#include <SushiAI/graph/builder.hpp>
#include "block_attributes.hpp"
#include "residual_branch.hpp"

namespace SushiAI
{
    namespace Vision::Blocks
    {
        PSABlock::PSABlock(int64_t channels, int64_t heads, NN::NormOptions norm) noexcept
            : attn(channels, heads, norm),
              ffn(Conv(channels, 2 * channels, Detail::K_POINTWISE, Detail::K_POINTWISE, norm),
                  ConvLinear(2 * channels, channels, Detail::K_POINTWISE, Detail::K_POINTWISE,
                             norm))
        {
            Detail::mark_branch_end(attn.proj);
            Detail::mark_branch_end(ffn.layer<1>());
        }

        Graph::ValueID PSABlock::forward(const NN::Trace& trace, Graph::ValueID x) noexcept
        {
            const Graph::GraphBuilder& builder = trace.builder();
            const Graph::ValueID attended = NN::trace_layer(attn, trace, x);
            const Graph::ValueID mixed = trace.value_or_fail(builder.add(x, attended), x);
            const Graph::ValueID fed = NN::trace_layer(ffn, trace, mixed);

            return trace.value_or_fail(builder.add(mixed, fed), mixed);
        }

        Result<Shape> PSABlock::output_shape(const Shape& input) const noexcept
        {
            // attn and ffn each keep the per-sample shape, and each refuses a width it cannot read.
            SA_TRY_ASSIGN(const Shape attended, attn.output_shape(input));

            return ffn.output_shape(attended);
        }

    } // namespace Vision::Blocks
} // namespace SushiAI
