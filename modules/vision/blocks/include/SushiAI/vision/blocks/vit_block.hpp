/**************************************************************************/
/* vit_block.hpp                                                          */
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
 * @file vit_block.hpp
 * @brief Declares ViTBlock, one pre-norm transformer block over patch tokens.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <tuple>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/drop_path.hpp>
#include <SushiAI/nn/layer_scale.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/vision/blocks/token_attention.hpp>
#include <SushiAI/vision/blocks/token_feed_forward.hpp>
#include <SushiAI/vision/blocks/token_norm.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        /** @brief Holds what a ViTBlock is built from. */
        struct ViTBlockOptions
        {
            std::int64_t dim = 0;    /**< Width of a token. */
            std::int64_t heads = 1;  /**< Attention heads. */
            std::int64_t hidden = 0; /**< Width inside the feed-forward. */
            TokenNormKind norm = TokenNormKind::Layer;
            TokenFeedForwardKind feed_forward = TokenFeedForwardKind::Gelu;
            bool qkv_bias = true;
            bool qk_norm = false;
            bool rotary = true;          /**< Turns queries and keys by patch positions. */
            std::int64_t registers = 0;  /**< Leading tokens that are not patches. */
            std::int64_t grid_width = 0; /**< Patches per row; 0 reads a square grid. */
            double layer_scale = NN::K_LAYER_SCALE_INIT;
            double drop_path = 0.0;
        };

        /** @brief Attends a token sequence, then feeds it forward, each behind a norm. */
        struct ViTBlock
        {
            TokenNorm norm1{};        /**< Normalises before attention. */
            TokenAttention attn{};    /**< The self-attention. */
            NN::LayerScale ls1{};     /**< Scales the attention branch. */
            TokenNorm norm2{};        /**< Normalises before the feed-forward. */
            TokenFeedForward mlp{};   /**< The feed-forward. */
            NN::LayerScale ls2{};     /**< Scales the feed-forward branch. */
            NN::DropPath drop_path{}; /**< Drops whole samples from each branch. */

            /** @brief Builds a block of no width, which no input fits. */
            ViTBlock() = default;

            /**
             * @brief Describes the block @p options states.
             * @pre check_token_heads() accepts dim and heads, and hidden is positive.
             */
            explicit ViTBlock(const ViTBlockOptions& options) noexcept;

            /** @brief Lists the two branches. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{NN::child("norm1", &ViTBlock::norm1),
                                  NN::child("attn", &ViTBlock::attn),
                                  NN::child("ls1", &ViTBlock::ls1),
                                  NN::child("norm2", &ViTBlock::norm2),
                                  NN::child("mlp", &ViTBlock::mlp),
                                  NN::child("ls2", &ViTBlock::ls2),
                                  NN::child("drop_path", &ViTBlock::drop_path)};
            }

            /** @brief Traces both residual branches over the [N, T, dim] @p x. */
            Graph::ValueID forward(const NN::Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns the [T, dim] @p input, which the block keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(NN::TraceModule<ViTBlock>, "ViTBlock must satisfy the TraceModule contract");

        /**
         * @brief Builds a "vit_block" row: "heads", with "hidden", "feed_forward", "norm",
         *        "qkv_bias", "qk_norm", "rotary", "registers", "grid_width", "layer_scale" and
         *        "drop_path".
         */
        [[nodiscard]] Result<std::unique_ptr<NN::Node>> make_vit_block_node(
            NN::ShapeSpan inputs, const Config::Value& attributes,
            std::string_view context) noexcept;
    } // namespace Vision::Blocks
} // namespace SushiAI
