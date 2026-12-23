/**************************************************************************/
/* rotary_turn.hpp                                                        */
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
 * @file rotary_turn.hpp
 * @brief Declares the turn of channel pairs by position and the RotaryTurn layer.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <tuple>
#include <vector>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/trace.hpp>

namespace SushiAI
{
    namespace NN
    {
        /** @brief Holds the base of the rotary frequencies: pair i turns base^(-i / pairs). */
        inline constexpr double K_ROTARY_BASE = 10000.0;

        /**
         * @brief Returns position * K_ROTARY_BASE^(-pair / pairs), the angle in radians.
         * @param pair In [0, pairs).
         * @param pairs Positive.
         */
        [[nodiscard]] double rotary_angle(std::int64_t position, std::int64_t pair,
                                          std::int64_t pairs) noexcept;

        /** @brief Holds the [rows, pairs] cosines and sines of a layout as host numbers. */
        struct RotaryTables
        {
            std::vector<double> cosines; /**< cos of each angle, row by row. */
            std::vector<double> sines;   /**< sin of each angle, row by row. */
        };

        /**
         * @brief Returns the tables of @p height by @p width positions after @p leading rows that
         *        do not turn; the first half of the pairs turns by y and the second by x.
         * @param pairs Positive and even.
         */
        [[nodiscard]] RotaryTables rotary_grid_tables(std::int64_t leading, std::int64_t height,
                                                      std::int64_t width, std::int64_t pairs);

        /** @brief Holds the [rows, pairs] cosines and sines the rows of a value turn by. */
        struct RotaryAngles
        {
            Graph::ValueID cosine = Graph::K_NO_VALUE; /**< cos of each angle. */
            Graph::ValueID sine = Graph::K_NO_VALUE;   /**< sin of each angle. */
        };

        /**
         * @brief Turns each channel pair of a [batch, rows, width] value by its row's angles.
         *
         * The width is cut into @p groups equal groups that turn alike; pair i of a group is
         * channel i of its first half with channel i of its second half.
         *
         * @return The turned value, or the refusal of an emitter.
         */
        [[nodiscard]] Result<Graph::ValueID> emit_rotary_turn(
            const Graph::GraphBuilder& builder, Graph::ValueID x, const RotaryAngles& angles,
            std::int64_t groups) noexcept;

        /**
         * @brief Turns channel pairs by the position of a [N, T, width] sequence, or by the
         *        (y, x) of a [N, H, W, width] map, whose first half of pairs turns by y.
         */
        struct RotaryTurn
        {
            std::int64_t groups = 1; /**< Parts of the width that turn alike. */

            /** @brief Lists no state: the layer has no parameter and no buffer. */
            static constexpr auto fields() noexcept
            {
                return std::tuple<>{};
            }

            /**
             * @brief Traces the turn with the angles of every position in two host tables.
             * @return The value, or @p x after trace.fail() for an input that does not fit.
             */
            Graph::ValueID forward(const Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p input, the shape the layer keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(TraceModule<RotaryTurn>, "RotaryTurn must satisfy the TraceModule contract");

        /**
         * @brief Builds a RotaryTurn node from the optional "groups" (1).
         * @return The node, or InvalidDescription when the input's widths cannot be turned.
         */
        [[nodiscard]] Result<std::unique_ptr<Node>> make_rotary_turn_node(
            ShapeSpan inputs, const Config::Value& attributes, std::string_view context) noexcept;

    } // namespace NN
} // namespace SushiAI
