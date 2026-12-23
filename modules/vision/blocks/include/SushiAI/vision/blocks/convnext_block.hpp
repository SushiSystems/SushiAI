/**************************************************************************/
/* convnext_block.hpp                                                     */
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
 * @file convnext_block.hpp
 * @brief Declares ConvNeXtBlock, a large depthwise convolution followed by a pointwise MLP.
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
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/drop_path.hpp>
#include <SushiAI/nn/layer_scale.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/vision/blocks/global_response_norm.hpp>
#include <SushiAI/vision/blocks/token_norm.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        /** @brief Holds the starting LayerScale gain ConvNeXt states. */
        inline constexpr double K_CONVNEXT_LAYER_SCALE = 1e-6;

        /** @brief Holds what a ConvNeXtBlock is built from. */
        struct ConvNeXtBlockOptions
        {
            std::int64_t channels = 0; /**< Channels in and out. */
            std::int64_t hidden = 0;   /**< Channels between the two 1x1 layers. */
            std::int64_t kernel = 7;   /**< Side of the depthwise window, odd. */
            TokenNormKind norm = TokenNormKind::Layer;
            bool response_norm = false; /**< Whether GRN follows the GELU. */
            double layer_scale = K_CONVNEXT_LAYER_SCALE;
            double drop_path = 0.0;
        };

        /** @brief Adds a depthwise convolution, a norm and an inverted bottleneck to its input. */
        struct ConvNeXtBlock
        {
            NN::Conv2d dwconv{};          /**< The depthwise convolution, one group per channel. */
            TokenNorm norm{};             /**< Normalises the channels. */
            NN::Linear pwconv1{};         /**< channels to hidden. */
            GlobalResponseNorm grn{};     /**< Traced when response_norm. */
            NN::Linear pwconv2{};         /**< hidden to channels. */
            NN::LayerScale gamma{};       /**< Scales the branch. */
            NN::DropPath drop_path{};     /**< Drops whole samples from the branch. */
            bool response_norm = false;   /**< Whether grn runs. */

            /** @brief Builds a block of no width, which no input fits. */
            ConvNeXtBlock() = default;

            /**
             * @brief Describes the block @p options states.
             * @pre channels and hidden are positive and kernel is odd.
             */
            explicit ConvNeXtBlock(const ConvNeXtBlockOptions& options) noexcept;

            /** @brief Lists the branch in the order it runs. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{NN::child("dwconv", &ConvNeXtBlock::dwconv),
                                  NN::child("norm", &ConvNeXtBlock::norm),
                                  NN::child("pwconv1", &ConvNeXtBlock::pwconv1),
                                  NN::child("grn", &ConvNeXtBlock::grn),
                                  NN::child("pwconv2", &ConvNeXtBlock::pwconv2),
                                  NN::child("gamma", &ConvNeXtBlock::gamma),
                                  NN::child("drop_path", &ConvNeXtBlock::drop_path)};
            }

            /** @brief Traces the block over the [N, H, W, channels] @p x. */
            Graph::ValueID forward(const NN::Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns the [H, W, C] @p input, which the block keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(NN::TraceModule<ConvNeXtBlock>,
                      "ConvNeXtBlock must satisfy the TraceModule contract");

        /**
         * @brief Builds a "convnext_block" row: optional "hidden", "kernel", "norm",
         *        "response_norm", "layer_scale" and "drop_path".
         */
        [[nodiscard]] Result<std::unique_ptr<NN::Node>> make_convnext_block_node(
            NN::ShapeSpan inputs, const Config::Value& attributes,
            std::string_view context) noexcept;
    } // namespace Vision::Blocks
} // namespace SushiAI
