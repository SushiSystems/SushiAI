/**************************************************************************/
/* rotary_turn.cpp                                                        */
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
 * @file rotary_turn.cpp
 * @brief Implements the channel pair turn and the RotaryTurn layer.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/rotary_turn.hpp>

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/traced.hpp>
#include <SushiAI/nn/node_attributes.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Holds the channels that turn together. */
            constexpr std::int64_t K_PAIR = 2;

            /** @brief Holds the factor that gives the sine of the opposite angle. */
            constexpr double K_NEGATED = -1.0;

            /** @brief Names the key that holds a row's group count. */
            constexpr std::string_view K_GROUPS_KEY = "groups";

            /** @brief Lists every key a "rotary_turn" row accepts. */
            constexpr std::string_view K_ROTARY_TURN_KEYS[] = {K_GROUPS_KEY};

            /** @brief Holds the extents of the value a turn reads. */
            struct Extents
            {
                std::int64_t batch = 0;  /**< N, the number of sequences. */
                std::int64_t rows = 0;   /**< The positions the value holds. */
                std::int64_t width = 0;  /**< The channels of a position. */
                std::int64_t groups = 0; /**< The parts of the width that turn alike. */
            };

            /** @brief Returns @p value, converted when its element type is not @p dtype. */
            [[nodiscard]] Graph::Traced as_type(const Graph::GraphBuilder& builder,
                                                const Graph::Traced& value, DType dtype)
            {
                SA_TRY_ASSIGN(const Graph::ValueID id, value);
                if (builder.graph().value(id).dtype == dtype)
                    return id;

                return builder.cast(id, dtype);
            }

            /**
             * @brief Joins @p first and @p second once per group into the [rows * width]
             *        vector that weighs every channel of a row.
             */
            [[nodiscard]] Graph::Traced spread(const Graph::GraphBuilder& builder,
                                               Graph::ValueID first, Graph::ValueID second,
                                               const Extents& e)
            {
                std::vector<Graph::ValueID> halves;
                halves.reserve(static_cast<std::size_t>(K_PAIR * e.groups));
                for (std::int64_t group = 0; group < e.groups; ++group)
                {
                    halves.push_back(first);
                    halves.push_back(second);
                }

                const Graph::Traced joined = builder.concat_channels(
                    SushiRuntime::span<const Graph::ValueID>(halves.data(), halves.size()));

                return builder.reshape(joined, Shape{e.rows * e.width});
            }

            /**
             * @brief Returns x * cos + swapped(x) * (-sin, sin), where swapped() exchanges
             *        the two halves of each group.
             */
            [[nodiscard]] Result<Graph::ValueID> turn(const Graph::GraphBuilder& builder,
                                                      Graph::ValueID x, const RotaryAngles& angles,
                                                      const Extents& e)
            {
                const std::int64_t group = e.width / e.groups;
                const std::int64_t pairs = group / K_PAIR;
                const std::int64_t flat = e.rows * e.width;

                // By value: every emission below grows the value table.
                const DType dtype = builder.graph().value(x).dtype;
                const Shape by_row{1, e.rows, 1, pairs};
                SA_TRY_ASSIGN(const Graph::ValueID cosine,
                              as_type(builder, builder.reshape(angles.cosine, by_row), dtype));
                SA_TRY_ASSIGN(const Graph::ValueID sine,
                              as_type(builder, builder.reshape(angles.sine, by_row), dtype));

                const Graph::Traced kept_weight = spread(builder, cosine, cosine, e);
                SA_TRY_ASSIGN(const Graph::ValueID negated_sine, builder.scale(sine, K_NEGATED));
                const Graph::Traced crossed_weight = spread(builder, negated_sine, sine, e);
                const Graph::ValueID no_shift = builder.zeros(Shape{flat}, dtype);

                // The channel emitters read rank 4, so a group stands as the channel axis.
                SA_TRY_ASSIGN(const Graph::ValueID grouped,
                              builder.reshape(x, Shape{e.batch, e.rows, e.groups, group}));
                SA_TRY_ASSIGN(const Graph::ValueID second_half,
                              builder.slice_channels(grouped, pairs, pairs));
                SA_TRY_ASSIGN(const Graph::ValueID first_half,
                              builder.slice_channels(grouped, 0, pairs));
                const Graph::ValueID halves[] = {second_half, first_half};
                const Graph::Traced swapped = builder.concat_channels(
                    SushiRuntime::span<const Graph::ValueID>(halves, K_PAIR));

                // A weight per position and channel is a weight per channel of [N, 1, 1, T * C].
                const Shape by_sequence{e.batch, 1, 1, flat};
                const Graph::Traced kept = builder.channel_affine(
                    builder.reshape(x, by_sequence), kept_weight, no_shift);
                const Graph::Traced crossed = builder.channel_affine(
                    builder.reshape(swapped, by_sequence), crossed_weight, no_shift);
                SA_TRY_ASSIGN(const Graph::ValueID turned,
                              builder.reshape(builder.add(kept, crossed),
                                              Shape{e.batch, e.rows, e.width}));

                return turned;
            }

            /** @brief Returns InvalidDescription unless @p groups cuts @p width into pairs. */
            [[nodiscard]] Status check_widths(std::int64_t width, std::int64_t groups,
                                              bool grid)
            {
                const std::int64_t unit = grid ? K_PAIR * K_PAIR : K_PAIR;
                SA_FAIL_IF(width <= 0 || groups <= 0 || width % groups != 0 ||
                               (width / groups) % unit != 0,
                           StatusCode::InvalidDescription,
                           "RotaryTurn needs groups that cut the width into multiples of {}; "
                           "got width={} groups={}",
                           unit, width, groups);

                return Status();
            }

            /** @brief Returns the tables of a sequence, which turns every pair by its position. */
            [[nodiscard]] RotaryTables sequence_tables(std::int64_t length, std::int64_t pairs)
            {
                RotaryTables tables;
                for (std::int64_t position = 0; position < length; ++position)
                {
                    for (std::int64_t pair = 0; pair < pairs; ++pair)
                    {
                        const double angle = rotary_angle(position, pair, pairs);
                        tables.cosines.push_back(std::cos(angle));
                        tables.sines.push_back(std::sin(angle));
                    }
                }

                return tables;
            }

            /** @brief Traces the layer over @p x, or returns why it does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_positions(const RotaryTurn& layer,
                                                                 const Trace& trace,
                                                                 Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();

                // The description is copied; declaring a table grows the value table.
                const Shape shape = builder.graph().value(x).shape;
                const DType dtype = builder.graph().value(x).dtype;
                SA_FAIL_IF(shape.rank() != 3 && shape.rank() != 4, StatusCode::InvalidDescription,
                           "RotaryTurn needs [N, T, C] or [N, H, W, C]; got {}",
                           shape.to_string());
                const bool grid = shape.rank() == 4;
                const std::int64_t width = shape[shape.rank() - 1];
                SA_TRY(check_widths(width, layer.groups, grid));

                const std::int64_t height = grid ? shape[1] : 1;
                const std::int64_t columns = grid ? shape[2] : shape[1];
                const std::int64_t rows = height * columns;
                const std::int64_t pairs = width / layer.groups / K_PAIR;
                const DType table = dtype == DType::Float64 ? DType::Float64 : DType::Float32;

                RotaryTables tables = grid
                                          ? rotary_grid_tables(0, height, columns, pairs)
                                          : sequence_tables(columns, pairs);
                RotaryAngles angles;
                SA_TRY_ASSIGN(angles.cosine,
                              trace.host_table(Shape{rows, pairs}, "rotary_turn_cosine", table,
                                               std::move(tables.cosines)));
                SA_TRY_ASSIGN(angles.sine,
                              trace.host_table(Shape{rows, pairs}, "rotary_turn_sine", table,
                                               std::move(tables.sines)));

                SA_TRY_ASSIGN(const Graph::ValueID flat,
                              builder.reshape(x, Shape{shape[0], rows, width}));
                SA_TRY_ASSIGN(const Graph::ValueID turned,
                              emit_rotary_turn(builder, flat, angles, layer.groups));
                SA_TRY_ASSIGN(const Graph::ValueID shaped, builder.reshape(turned, shape));

                return shaped;
            }
        } // namespace

        double rotary_angle(std::int64_t position, std::int64_t pair, std::int64_t pairs) noexcept
        {
            const double exponent = -static_cast<double>(pair) / static_cast<double>(pairs);

            return static_cast<double>(position) * std::pow(K_ROTARY_BASE, exponent);
        }

        RotaryTables rotary_grid_tables(std::int64_t leading, std::int64_t height,
                                        std::int64_t width, std::int64_t pairs)
        {
            const std::int64_t half = pairs / K_PAIR;
            RotaryTables tables;
            tables.cosines.assign(static_cast<std::size_t>(leading * pairs), 1.0);
            tables.sines.assign(static_cast<std::size_t>(leading * pairs), 0.0);
            for (std::int64_t y = 0; y < height; ++y)
            {
                for (std::int64_t x = 0; x < width; ++x)
                {
                    for (std::int64_t pair = 0; pair < pairs; ++pair)
                    {
                        const double angle = rotary_angle(pair < half ? y : x, pair % half, half);
                        tables.cosines.push_back(std::cos(angle));
                        tables.sines.push_back(std::sin(angle));
                    }
                }
            }

            return tables;
        }

        Result<Graph::ValueID> emit_rotary_turn(const Graph::GraphBuilder& builder,
                                                Graph::ValueID x, const RotaryAngles& angles,
                                                std::int64_t groups) noexcept
        {
            const Shape shape = builder.graph().value(x).shape;
            SA_FAIL_IF(shape.rank() != 3, StatusCode::InvalidDescription,
                       "a rotary turn reads [batch, rows, width]; got {}", shape.to_string());
            SA_TRY(check_widths(shape[2], groups, false));

            return turn(builder, x, angles, Extents{shape[0], shape[1], shape[2], groups});
        }

        Graph::ValueID RotaryTurn::forward(const Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_positions(*this, trace, x), x);
        }

        Result<Shape> RotaryTurn::output_shape(const Shape& input) const noexcept
        {
            return input;
        }

        Result<std::unique_ptr<Node>> make_rotary_turn_node(ShapeSpan inputs,
                                                            const Config::Value& attributes,
                                                            std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_ROTARY_TURN_KEYS),
                                               context));
            SA_FAIL_IF(inputs.size() != 1 || (inputs[0].rank() != 2 && inputs[0].rank() != 3),
                       StatusCode::InvalidDescription,
                       "{} reads one [T, C] or [H, W, C] input, but it was given {}", context,
                       inputs.size());

            const Shape input = inputs[0];
            RotaryTurn layer{};
            SA_TRY_ASSIGN(layer.groups, Detail::read_positive_int_or(attributes, K_GROUPS_KEY,
                                                                     context, layer.groups));
            SA_TRY(SA_ANNOTATE(check_widths(input[input.rank() - 1], layer.groups,
                                            input.rank() == 3),
                               "{}", context));

            return Detail::wrap_block(std::move(layer), input);
        }

    } // namespace NN
} // namespace SushiAI
