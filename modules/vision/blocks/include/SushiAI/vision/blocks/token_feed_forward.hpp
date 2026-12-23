/**************************************************************************/
/* token_feed_forward.hpp                                                 */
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
 * @file token_feed_forward.hpp
 * @brief Declares TokenFeedForward, the MLP or SwiGLU half of a transformer block.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <tuple>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/gated_feed_forward.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        /** @brief Names the two layers a TokenFeedForward runs between its tokens' channels. */
        enum class TokenFeedForwardKind : std::uint8_t
        {
            Gelu,   /**< Linear, GELU, Linear. */
            SwiGlu, /**< SiLU-gated product of two Linear layers, then a Linear. */
        };

        /**
         * @brief Widens the last axis of a value and narrows it again.
         *
         * Only the chosen kind declares parameters.
         */
        struct TokenFeedForward
        {
            TokenFeedForwardKind kind = TokenFeedForwardKind::Gelu; /**< The layers that run. */
            NN::Linear fc1{};              /**< dim to hidden, traced when kind is Gelu. */
            NN::Linear fc2{};              /**< hidden to dim, traced when kind is Gelu. */
            NN::GatedFeedForward gated{};  /**< Traced when kind is SwiGlu. */

            /** @brief Builds a layer of no width, which no input fits. */
            TokenFeedForward() = default;

            /**
             * @brief Describes a feed-forward of @p hidden channels inside a residual branch.
             * @pre @p dim and @p hidden are positive.
             */
            TokenFeedForward(std::int64_t dim, std::int64_t hidden,
                             TokenFeedForwardKind kind) noexcept;

            /** @brief Lists both kinds. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{NN::child("fc1", &TokenFeedForward::fc1),
                                  NN::child("fc2", &TokenFeedForward::fc2),
                                  NN::inline_child(&TokenFeedForward::gated)};
            }

            /** @brief Traces the layers over the last axis of @p x. */
            Graph::ValueID forward(const NN::Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p input, the shape the layer keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(NN::TraceModule<TokenFeedForward>,
                      "TokenFeedForward must satisfy the TraceModule contract");
    } // namespace Vision::Blocks
} // namespace SushiAI
