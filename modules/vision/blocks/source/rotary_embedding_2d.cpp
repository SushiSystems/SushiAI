/**************************************************************************/
/* rotary_embedding_2d.cpp                                                */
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
 * @file rotary_embedding_2d.cpp
 * @brief Implements the angle tables and the trace of RotaryEmbedding2D.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/rotary_embedding_2d.hpp>

#include <cmath>
#include <utility>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/rotary_turn.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace
        {
            /** @brief Holds the channels that turn together. */
            constexpr std::int64_t K_PAIR = 2;

            /** @brief Returns the side of a square of @p count patches, or 0 for no square. */
            [[nodiscard]] std::int64_t square_side(std::int64_t count)
            {
                if (count <= 0)
                    return 0;

                const auto side = static_cast<std::int64_t>(
                    std::llround(std::sqrt(static_cast<double>(count))));
                return side * side == count ? side : 0;
            }

            /** @brief Traces the turn of @p x, or returns why it does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_turned(const RotaryEmbedding2D& layer,
                                                              const NN::Trace& trace,
                                                              Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();

                // Held by value: declaring a table grows the value table.
                const Shape shape = builder.graph().value(x).shape;
                const DType dtype = builder.graph().value(x).dtype;
                SA_FAIL_IF(shape.rank() != 3, StatusCode::InvalidDescription,
                           "RotaryEmbedding2D needs a [N, T, C] input; got {}",
                           shape.to_string());

                SA_FAIL_IF(layer.groups <= 0 || shape[2] % layer.groups != 0,
                           StatusCode::InvalidDescription,
                           "RotaryEmbedding2D needs a width its {} groups divide; got {}",
                           layer.groups, shape[2]);
                SA_TRY_ASSIGN(const std::int64_t width,
                              layer.columns_of(shape[1], shape[2] / layer.groups));
                const std::int64_t patches = shape[1] - layer.registers;

                const std::int64_t pairs = shape[2] / layer.groups / K_PAIR;
                const DType table = dtype == DType::Float64 ? DType::Float64 : DType::Float32;
                NN::RotaryTables tables =
                    NN::rotary_grid_tables(layer.registers, patches / width, width, pairs);
                NN::RotaryAngles angles;
                SA_TRY_ASSIGN(angles.cosine,
                              trace.host_table(Shape{shape[1], pairs}, "rotary_2d_cosine", table,
                                               std::move(tables.cosines)));
                SA_TRY_ASSIGN(angles.sine,
                              trace.host_table(Shape{shape[1], pairs}, "rotary_2d_sine", table,
                                               std::move(tables.sines)));

                return NN::emit_rotary_turn(builder, x, angles, layer.groups);
            }
        } // namespace

        Result<std::int64_t> RotaryEmbedding2D::columns_of(std::int64_t tokens,
                                                           std::int64_t dim_per_group) const
            noexcept
        {
            const std::int64_t patches = tokens - registers;
            const std::int64_t width = grid_width > 0 ? grid_width : square_side(patches);
            SA_FAIL_IF(registers < 0 || width <= 0 || patches <= 0 || patches % width != 0,
                       StatusCode::InvalidDescription,
                       "RotaryEmbedding2D: {} tokens with {} registers do not fill a grid; state "
                       "grid_width",
                       tokens, registers);
            SA_FAIL_IF(dim_per_group <= 0 || dim_per_group % (K_PAIR * K_PAIR) != 0,
                       StatusCode::InvalidDescription,
                       "RotaryEmbedding2D needs a group width that is a multiple of {}; got {}",
                       K_PAIR * K_PAIR, dim_per_group);

            return width;
        }

        Graph::ValueID RotaryEmbedding2D::forward(const NN::Trace& trace,
                                                  Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_turned(*this, trace, x), x);
        }

        Result<Shape> RotaryEmbedding2D::output_shape(const Shape& input) const noexcept
        {
            return input;
        }
    } // namespace Vision::Blocks
} // namespace SushiAI
