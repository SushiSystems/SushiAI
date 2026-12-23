/**************************************************************************/
/* token_attention.cpp                                                    */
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
 * @file token_attention.cpp
 * @brief Implements the queries, keys, values and heads of TokenAttention.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/token_attention.hpp>

#include <array>
#include <cmath>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/graph/builder.hpp>
#include "last_axis.hpp"
#include "transformer_attributes.hpp"

namespace SushiAI
{
    namespace Vision::Blocks
    {
        Status check_token_heads(std::int64_t dim, std::int64_t heads) noexcept
        {
            SA_FAIL_IF(dim <= 0 || heads <= 0 || dim % heads != 0,
                       StatusCode::InvalidDescription,
                       "attention needs a positive width that its head count divides; got {} "
                       "channels and {} heads",
                       dim, heads);

            return Status();
        }

        namespace
        {
            /** @brief Holds the queries, the keys and the values qkv emits. */
            constexpr std::int64_t K_PROJECTIONS = 3;

            /** @brief Holds the queries and keys the rotary positions turn. */
            constexpr std::int64_t K_TURNED = 2;

            /** @brief Holds the per-sample order that swaps the tokens of [T, H, d] and heads. */
            constexpr std::array<std::int64_t, 3> K_SWAP_HEADS{1, 0, 2};

            /** @brief Holds the extents of a split. */
            struct Extents
            {
                std::int64_t batch = 0;  /**< N. */
                std::int64_t tokens = 0; /**< T. */
                std::int64_t heads = 0;  /**< H. */
                std::int64_t width = 0;  /**< dim / H. */
                std::int64_t dim = 0;    /**< H * width. */
            };

            /** @brief Returns the [N * H, T, width] heads of a [N, T, dim] value of any rank. */
            [[nodiscard]] Result<Graph::ValueID> split_heads(const Graph::GraphBuilder& builder,
                                                             Graph::ValueID value,
                                                             const Extents& e)
            {
                const SushiRuntime::span<const std::int64_t> swap(K_SWAP_HEADS.data(),
                                                                  K_SWAP_HEADS.size());
                SA_TRY_ASSIGN(const Graph::ValueID grouped,
                              builder.reshape(value,
                                              Shape{e.batch, e.tokens, e.heads, e.width}));
                SA_TRY_ASSIGN(const Graph::ValueID moved, builder.transpose(grouped, swap));
                SA_TRY_ASSIGN(const Graph::ValueID joined,
                              builder.reshape(moved,
                                              Shape{e.batch * e.heads, e.tokens, e.width}));

                return joined;
            }

            /** @brief Returns [N, T, dim] from the [N * H, T, width] heads. */
            [[nodiscard]] Result<Graph::ValueID> join_heads(const Graph::GraphBuilder& builder,
                                                            Graph::ValueID value,
                                                            const Extents& e)
            {
                const SushiRuntime::span<const std::int64_t> swap(K_SWAP_HEADS.data(),
                                                                  K_SWAP_HEADS.size());
                SA_TRY_ASSIGN(const Graph::ValueID grouped,
                              builder.reshape(value,
                                              Shape{e.batch, e.heads, e.tokens, e.width}));
                SA_TRY_ASSIGN(const Graph::ValueID moved, builder.transpose(grouped, swap));
                SA_TRY_ASSIGN(const Graph::ValueID joined,
                              builder.reshape(moved, Shape{e.batch, e.tokens, e.dim}));

                return joined;
            }

            /** @brief Returns @p value normalised head by head, as [N, T, 1, dim]. */
            [[nodiscard]] Result<Graph::ValueID> normalise_heads(NN::RMSNorm& norm,
                                                                 const NN::Trace& trace,
                                                                 Graph::ValueID value,
                                                                 const Extents& e)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                SA_TRY_ASSIGN(const Graph::ValueID grouped,
                              builder.reshape(value,
                                              Shape{e.batch, e.tokens, e.heads, e.width}));
                const Graph::ValueID normalised = NN::trace_layer(norm, trace, grouped);
                SA_TRY(trace.status());
                SA_TRY_ASSIGN(const Graph::ValueID flat,
                              builder.reshape(normalised, Shape{e.batch, e.tokens, 1, e.dim}));

                return flat;
            }

            /** @brief Turns the [N, T, 1, dim] queries and keys by one pair of angle tables. */
            [[nodiscard]] Status turn_positions(RotaryEmbedding2D& positions,
                                                const NN::Trace& trace, Graph::ValueID& queries,
                                                Graph::ValueID& keys, const Extents& e)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                const Graph::ValueID both[] = {queries, keys};
                SA_TRY_ASSIGN(const Graph::ValueID joined,
                              builder.concat_channels(SushiRuntime::span<const Graph::ValueID>(
                                  both, K_TURNED)));
                SA_TRY_ASSIGN(const Graph::ValueID rows,
                              builder.reshape(joined,
                                              Shape{e.batch, e.tokens, K_TURNED * e.dim}));
                const Graph::ValueID turned = NN::trace_layer(positions, trace, rows);
                SA_TRY(trace.status());
                SA_TRY_ASSIGN(const Graph::ValueID planes,
                              builder.reshape(turned,
                                              Shape{e.batch, e.tokens, 1, K_TURNED * e.dim}));
                SA_TRY_ASSIGN(queries, builder.slice_channels(planes, 0, e.dim));
                SA_TRY_ASSIGN(keys, builder.slice_channels(planes, e.dim, e.dim));

                return Status();
            }

            /** @brief Traces the block, or returns why @p x does not fit it. */
            [[nodiscard]] Result<Graph::ValueID> trace_attention(TokenAttention& block,
                                                                 const NN::Trace& trace,
                                                                 Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();

                // Held by value: every emission below grows the value table.
                const Shape shape = builder.graph().value(x).shape;
                SA_TRY(check_token_heads(block.dim, block.heads));
                SA_FAIL_IF(shape.rank() != 3 || shape[2] != block.dim,
                           StatusCode::InvalidDescription,
                           "TokenAttention needs a [N, T, {}] input; got {}", block.dim,
                           shape.to_string());
                const Extents e{shape[0], shape[1], block.heads, block.dim / block.heads,
                                block.dim};

                SA_TRY_ASSIGN(const Graph::ValueID mixed,
                              Detail::trace_last_axis(block.qkv, trace, x));
                SA_TRY_ASSIGN(const Graph::ValueID planes,
                              builder.reshape(mixed, Shape{e.batch, e.tokens, 1,
                                                           K_PROJECTIONS * e.dim}));
                SA_TRY_ASSIGN(Graph::ValueID queries, builder.slice_channels(planes, 0, e.dim));
                SA_TRY_ASSIGN(Graph::ValueID keys, builder.slice_channels(planes, e.dim, e.dim));
                SA_TRY_ASSIGN(const Graph::ValueID values,
                              builder.slice_channels(planes, 2 * e.dim, e.dim));
                if (block.qk_norm)
                {
                    SA_TRY_ASSIGN(queries, normalise_heads(block.q_norm, trace, queries, e));
                    SA_TRY_ASSIGN(keys, normalise_heads(block.k_norm, trace, keys, e));
                }
                if (block.rotary)
                    SA_TRY(turn_positions(block.positions, trace, queries, keys, e));

                SA_TRY_ASSIGN(const Graph::ValueID q, split_heads(builder, queries, e));
                SA_TRY_ASSIGN(const Graph::ValueID k, split_heads(builder, keys, e));
                SA_TRY_ASSIGN(const Graph::ValueID v, split_heads(builder, values, e));
                const double scale = 1.0 / std::sqrt(static_cast<double>(e.width));
                SA_TRY_ASSIGN(const Graph::ValueID scaled, builder.scale(q, scale));
                SA_TRY_ASSIGN(const Graph::ValueID weighed,
                              builder.matmul(builder.softmax(builder.matmul(scaled, k, false,
                                                                            true)),
                                             v));
                SA_TRY_ASSIGN(const Graph::ValueID joined, join_heads(builder, weighed, e));

                return Detail::trace_last_axis(block.proj, trace, joined);
            }
        } // namespace

        TokenAttention::TokenAttention(std::int64_t dim_stated, std::int64_t heads_stated,
                                       bool qkv_bias) noexcept
            : dim(dim_stated), heads(heads_stated)
        {
            const Status checked = check_token_heads(dim, heads);
            SA_FATAL_IF(!checked.is_ok(), "{}", checked.message());

            qkv = NN::Linear{dim, K_PROJECTIONS * dim, qkv_bias};
            qkv.weight_init = Detail::projection_init(false);
            proj = NN::Linear{dim, dim, true};
            proj.weight_init = Detail::projection_init(true);
            q_norm.dim = dim / heads;
            k_norm.dim = dim / heads;
            positions.groups = K_TURNED * heads;
        }

        Graph::ValueID TokenAttention::forward(const NN::Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_attention(*this, trace, x), x);
        }

        Result<Shape> TokenAttention::output_shape(const Shape& input) const noexcept
        {
            SA_FAIL_IF(input.rank() != 2 || input[1] != dim, StatusCode::InvalidDescription,
                       "TokenAttention needs a [T, {}] sample; got {}", dim, input.to_string());

            return input;
        }
    } // namespace Vision::Blocks
} // namespace SushiAI
