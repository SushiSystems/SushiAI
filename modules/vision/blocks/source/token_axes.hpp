/**************************************************************************/
/* token_axes.hpp                                                         */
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
 * @file token_axes.hpp
 * @brief Defines the swap, the slice and the join of the axes of a rank-3 token value.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace Detail
        {
            /** @brief Holds the per-sample order that swaps the two axes of [T, D]. */
            inline constexpr std::array<std::int64_t, 2> K_SWAP_TOKEN_AXES{1, 0};

            /** @brief Returns the [N, B, A] transpose of the [N, A, B] @p x. */
            [[nodiscard]] inline Result<Graph::ValueID> swap_token_axes(
                const Graph::GraphBuilder& builder, Graph::ValueID x)
            {
                SA_TRY_ASSIGN(const Graph::ValueID swapped,
                              builder.transpose(x, SushiRuntime::span<const std::int64_t>(
                                                       K_SWAP_TOKEN_AXES.data(),
                                                       K_SWAP_TOKEN_AXES.size())));

                return swapped;
            }

            /** @brief Returns entries [offset, offset + count) of the last axis of rank-3 @p x. */
            [[nodiscard]] inline Result<Graph::ValueID> slice_columns(
                const Graph::GraphBuilder& builder, Graph::ValueID x, std::int64_t offset,
                std::int64_t count)
            {
                const Shape shape = builder.graph().value(x).shape;
                SA_TRY_ASSIGN(const Graph::ValueID planes,
                              builder.reshape(x, Shape{shape[0], shape[1], 1, shape[2]}));
                SA_TRY_ASSIGN(const Graph::ValueID kept,
                              builder.slice_channels(planes, offset, count));
                SA_TRY_ASSIGN(const Graph::ValueID rows,
                              builder.reshape(kept, Shape{shape[0], shape[1], count}));

                return rows;
            }

            /** @brief Joins two [N, D, T] values along their last axis, @p front first. */
            [[nodiscard]] inline Result<Graph::ValueID> join_columns(
                const Graph::GraphBuilder& builder, Graph::ValueID front, Graph::ValueID back)
            {
                const Shape first = builder.graph().value(front).shape;
                const Shape second = builder.graph().value(back).shape;
                SA_TRY_ASSIGN(const Graph::ValueID head,
                              builder.reshape(front, Shape{first[0], first[1], 1, first[2]}));
                SA_TRY_ASSIGN(const Graph::ValueID tail,
                              builder.reshape(back, Shape{second[0], second[1], 1, second[2]}));
                const Graph::ValueID parts[] = {head, tail};
                SA_TRY_ASSIGN(const Graph::ValueID joined,
                              builder.concat_channels(
                                  SushiRuntime::span<const Graph::ValueID>(parts, 2)));
                SA_TRY_ASSIGN(const Graph::ValueID rows,
                              builder.reshape(joined,
                                              Shape{first[0], first[1], first[2] + second[2]}));

                return rows;
            }
        } // namespace Detail
    } // namespace Vision::Blocks
} // namespace SushiAI
