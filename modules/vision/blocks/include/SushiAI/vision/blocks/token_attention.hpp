/**************************************************************************/
/* token_attention.hpp                                                    */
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
 * @file token_attention.hpp
 * @brief Declares TokenAttention, the multi-head self-attention over a token sequence.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <tuple>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/rms_norm.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/vision/blocks/rotary_embedding_2d.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        /** @brief Returns InvalidDescription unless @p heads cuts @p dim into equal widths. */
        [[nodiscard]] Status check_token_heads(std::int64_t dim, std::int64_t heads) noexcept;

        /**
         * @brief Attends every token of a [N, T, dim] sequence to every other, head by head.
         *
         * Each head holds dim / heads channels; with rotary positions that width is a multiple of
         * four.
         */
        struct TokenAttention
        {
            std::int64_t dim = 0;         /**< Width of a token. */
            std::int64_t heads = 1;       /**< Heads the width is split into. */
            bool qk_norm = false;         /**< Normalises queries and keys head by head. */
            bool rotary = true;           /**< Turns queries and keys by patch positions. */
            NN::Linear qkv{};             /**< dim to queries, keys and values. */
            NN::Linear proj{};            /**< The joined heads to dim. */
            NN::RMSNorm q_norm{};         /**< Traced when qk_norm. */
            NN::RMSNorm k_norm{};         /**< Traced when qk_norm. */
            RotaryEmbedding2D positions{}; /**< Read when rotary. */

            /** @brief Builds an attention of no width, which no input fits. */
            TokenAttention() = default;

            /**
             * @brief Describes an attention of @p heads heads over @p dim channels.
             * @pre check_token_heads() accepts both counts.
             */
            TokenAttention(std::int64_t dim, std::int64_t heads, bool qkv_bias) noexcept;

            /** @brief Lists the projections and the two normalisations. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{NN::child("qkv", &TokenAttention::qkv),
                                  NN::child("q_norm", &TokenAttention::q_norm),
                                  NN::child("k_norm", &TokenAttention::k_norm),
                                  NN::child("proj", &TokenAttention::proj)};
            }

            /** @brief Traces the attention over the [N, T, dim] @p x. */
            Graph::ValueID forward(const NN::Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p input, the shape the layer keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(NN::TraceModule<TokenAttention>,
                      "TokenAttention must satisfy the TraceModule contract");
    } // namespace Vision::Blocks
} // namespace SushiAI
