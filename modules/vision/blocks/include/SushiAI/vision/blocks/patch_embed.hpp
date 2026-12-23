/**************************************************************************/
/* patch_embed.hpp                                                        */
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
 * @file patch_embed.hpp
 * @brief Declares PatchEmbed, the strided convolution that turns an image into patch tokens.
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
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/vision/blocks/token_norm.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        /** @brief Holds what a PatchEmbed is built from. */
        struct PatchEmbedOptions
        {
            std::int64_t channels = 0;  /**< Channels of the image. */
            std::int64_t dim = 0;       /**< Width of a token. */
            std::int64_t patch = 16;    /**< Side of a square patch, in pixels. */
            std::int64_t registers = 0; /**< Learnable tokens put before the patches. */
            bool normalise = false;     /**< Whether a norm follows the convolution. */
            TokenNormKind norm = TokenNormKind::Layer;
        };

        /**
         * @brief Maps a [N, H, W, C] image to [N, registers + H/patch * W/patch, dim] tokens.
         *
         * H and W are multiples of the patch side.
         */
        struct PatchEmbed
        {
            std::int64_t registers = 0;      /**< Learnable tokens put before the patches. */
            bool normalise = false;          /**< Whether norm runs over the patch tokens. */
            NN::Conv2d proj{};               /**< The patch convolution. */
            TokenNorm norm{};                /**< Traced when normalise. */
            NN::Parameter register_tokens{}; /**< [registers, dim], declared when registers. */

            /** @brief Builds an embedding of no width, which no input fits. */
            PatchEmbed() = default;

            /**
             * @brief Describes the embedding @p options states.
             * @pre channels, dim and patch are positive and registers is not negative.
             */
            explicit PatchEmbed(const PatchEmbedOptions& options) noexcept;

            /** @brief Lists the convolution, the norm and the register tokens. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{NN::child("proj", &PatchEmbed::proj),
                                  NN::child("norm", &PatchEmbed::norm),
                                  NN::field("register_tokens", &PatchEmbed::register_tokens)};
            }

            /** @brief Traces the tokens of the [N, H, W, C] image @p x. */
            Graph::ValueID forward(const NN::Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns the [T, dim] shape of one [H, W, C] sample. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(NN::TraceModule<PatchEmbed>, "PatchEmbed must satisfy the TraceModule contract");

        /**
         * @brief Builds a "patch_embed" row: "dim" and "patch", with "registers" and an optional
         *        "norm".
         */
        [[nodiscard]] Result<std::unique_ptr<NN::Node>> make_patch_embed_node(
            NN::ShapeSpan inputs, const Config::Value& attributes,
            std::string_view context) noexcept;
    } // namespace Vision::Blocks
} // namespace SushiAI
