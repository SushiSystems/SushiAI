/**************************************************************************/
/* rotary_embedding.cpp                                                   */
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
 * @file rotary_embedding.cpp
 * @brief Implements RotaryEmbedding's two traces and its width rule.
 * @author Mustafa Garip
 */

#include <SushiAI/language/blocks/rotary_embedding.hpp>

#include <cmath>
#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/language/blocks/incremental.hpp>
#include <SushiAI/language/blocks/rotary_positions.hpp>
#include <SushiAI/nn/rotary_turn.hpp>
#include "sequence.hpp"
#include "slice.hpp"

namespace SushiAI
{
    namespace Language::Blocks
    {
        namespace
        {
            /** @brief Names this block in a diagnostic. */
            constexpr std::string_view K_BLOCK = "RotaryEmbedding";

            /** @brief Holds the channels that turn together. */
            constexpr int64_t K_PAIR = 2;

            /** @brief Returns the element type of the host tables that serve @p dtype. */
            [[nodiscard]] constexpr DType table_type(DType dtype) noexcept
            {
                return dtype == DType::Float64 ? DType::Float64 : DType::Float32;
            }

            /** @brief Declares the cosines and the sines of positions 0 to rows - 1. */
            [[nodiscard]] Result<NN::RotaryAngles> declare_tables(const NN::Trace& trace,
                                                                  int64_t rows, int64_t pairs,
                                                                  DType dtype)
            {
                const std::size_t count = static_cast<std::size_t>(rows * pairs);
                std::vector<double> cosines(count);
                std::vector<double> sines(count);

                for (int64_t row = 0; row < rows; ++row)
                {
                    for (int64_t pair = 0; pair < pairs; ++pair)
                    {
                        const double angle = rotary_angle(row, pair, pairs);
                        const std::size_t at = static_cast<std::size_t>(row * pairs + pair);
                        cosines[at] = std::cos(angle);
                        sines[at] = std::sin(angle);
                    }
                }

                NN::RotaryAngles angles;
                SA_TRY_ASSIGN(angles.cosine,
                              trace.host_table(Shape{rows, pairs}, K_ROTARY_COSINE_LEAF, dtype,
                                               std::move(cosines)));
                SA_TRY_ASSIGN(angles.sine,
                              trace.host_table(Shape{rows, pairs}, K_ROTARY_SINE_LEAF, dtype,
                                               std::move(sines)));

                return angles;
            }

            /** @brief Traces the turn of every row, or returns why @p x or @p block misfits. */
            [[nodiscard]] Result<Graph::ValueID> trace_rows(const RotaryEmbedding& block,
                                                            const NN::Trace& trace,
                                                            Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                SA_TRY(check_rotary_widths(block.width, block.groups));
                SA_TRY_ASSIGN(const Shape sequence,
                              Detail::checked_sequence(builder, x, block.width, K_BLOCK));

                // By value: a declaration below grows the value table.
                const DType dtype = builder.graph().value(x).dtype;
                const int64_t pairs = block.width / block.groups / K_PAIR;
                SA_TRY_ASSIGN(const NN::RotaryAngles angles,
                              declare_tables(trace, sequence[1], pairs, table_type(dtype)));

                return NN::emit_rotary_turn(builder, x, angles, block.groups);
            }

            /** @brief Traces the turn of one fed position, or returns what does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_row(const RotaryEmbedding& block,
                                                           const NN::Trace& trace,
                                                           Graph::ValueID x, const Shape& sample)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                SA_TRY(check_rotary_widths(block.width, block.groups));
                SA_TRY(Detail::check_slice(builder, x, block.width, K_BLOCK));
                SA_TRY(Detail::window_of(sample, block.width, K_BLOCK));

                // By value: a declaration below grows the value table.
                const DType dtype = builder.graph().value(x).dtype;
                const Shape row{1, block.width / block.groups / K_PAIR};
                NN::RotaryAngles angles;
                SA_TRY_ASSIGN(angles.cosine, trace.feed(K_ROTARY_COSINE_LEAF, row, dtype));
                SA_TRY_ASSIGN(angles.sine, trace.feed(K_ROTARY_SINE_LEAF, row, dtype));

                return NN::emit_rotary_turn(builder, x, angles, block.groups);
            }
        } // namespace

        RotaryEmbedding::RotaryEmbedding(int64_t width_in, int64_t groups_in) noexcept
            : width(width_in), groups(groups_in)
        {

        }

        Graph::ValueID RotaryEmbedding::forward(const NN::Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_rows(*this, trace, x), x);
        }

        Graph::ValueID RotaryEmbedding::forward_incremental(const NN::Trace& trace,
                                                            Graph::ValueID x,
                                                            const Shape& sample) noexcept
        {
            return trace.value_or_fail(trace_row(*this, trace, x, sample), x);
        }

        Result<Shape> RotaryEmbedding::output_shape(const Shape& input) const noexcept
        {
            return input;
        }

        Status check_rotary_widths(int64_t width, int64_t groups) noexcept
        {
            SA_FAIL_IF(width <= 0 || groups <= 0 || width % groups != 0 ||
                           (width / groups) % K_PAIR != 0,
                       StatusCode::InvalidDescription,
                       "RotaryEmbedding turns channels in pairs, so it needs a positive width "
                       "that its group count cuts into parts of an even size; got width={} "
                       "groups={}",
                       width, groups);

            return Status();
        }

    } // namespace Language::Blocks
} // namespace SushiAI
