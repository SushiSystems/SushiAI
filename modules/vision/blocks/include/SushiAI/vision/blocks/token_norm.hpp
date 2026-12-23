/**************************************************************************/
/* token_norm.hpp                                                         */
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
 * @file token_norm.hpp
 * @brief Declares TokenNorm, the layer or RMS normalisation of a row's last axis.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <tuple>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/layer_norm.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/rms_norm.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        /** @brief Names the normalisation a TokenNorm runs. */
        enum class TokenNormKind : std::uint8_t
        {
            Layer, /**< Mean and variance over the last axis, with a gain and a bias. */
            Rms,   /**< Root mean square over the last axis, with a gain. */
        };

        /** @brief Holds the epsilon transformer and ConvNeXt normalisations use. */
        inline constexpr double K_TOKEN_NORM_EPSILON = 1e-6;

        /**
         * @brief Normalises the last axis by the kind it holds.
         *
         * Only the chosen kind declares parameters; its state is under "layer" or "rms".
         */
        struct TokenNorm
        {
            TokenNormKind kind = TokenNormKind::Layer; /**< The normalisation that runs. */
            NN::LayerNorm layer{};                     /**< Traced when kind is Layer. */
            NN::RMSNorm rms{};                         /**< Traced when kind is Rms. */

            /** @brief Builds a normalisation of no width, which no input fits. */
            TokenNorm() = default;

            /** @brief Describes a normalisation of @p dim channels. */
            TokenNorm(std::int64_t dim, TokenNormKind kind,
                      double epsilon = K_TOKEN_NORM_EPSILON) noexcept;

            /** @brief Lists both kinds. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{NN::child("layer", &TokenNorm::layer),
                                  NN::child("rms", &TokenNorm::rms)};
            }

            /** @brief Traces the normalisation over @p x, whose last axis is dim. */
            Graph::ValueID forward(const NN::Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p input, the shape the layer keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(NN::TraceModule<TokenNorm>, "TokenNorm must satisfy the TraceModule contract");
    } // namespace Vision::Blocks
} // namespace SushiAI
