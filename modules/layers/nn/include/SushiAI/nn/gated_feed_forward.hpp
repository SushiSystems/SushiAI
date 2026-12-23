/**************************************************************************/
/* gated_feed_forward.hpp                                                 */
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
 * @file gated_feed_forward.hpp
 * @brief Declares GatedFeedForward, the gated two-layer block of a sequence or a map.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <tuple>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/trace.hpp>

namespace SushiAI
{
    namespace NN
    {
        /** @brief Names the gate's activation: SiLU gives SwiGLU, GELU gives GeGLU. */
        enum class GateActivation : std::uint8_t
        {
            SiLU, /**< x * sigmoid(x). */
            GELU  /**< The Gaussian error linear unit. */
        };

        /**
         * @brief Computes down(act(gate(x)) * up(x)) over the last axis of any rank.
         */
        struct GatedFeedForward
        {
            std::int64_t dim = 0;                             /**< Extent of the last axis. */
            std::int64_t hidden = 0;                          /**< Width between the layers. */
            GateActivation activation = GateActivation::SiLU; /**< The gate's activation. */
            Linear gate{};                                    /**< dim to hidden, gated. */
            Linear up{};                                      /**< dim to hidden. */
            Linear down{};                                    /**< hidden to dim. */

            /** @brief Builds a block of no width, which no input fits. */
            GatedFeedForward() = default;

            /** @brief Describes the block; forward() checks the widths. */
            GatedFeedForward(std::int64_t dim, std::int64_t hidden, bool use_bias) noexcept;

            /** @brief Lists the three layers. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{child("gate", &GatedFeedForward::gate),
                                  child("up", &GatedFeedForward::up),
                                  child("down", &GatedFeedForward::down)};
            }

            /**
             * @brief Traces the block over @p x, whose last extent is dim.
             * @return The value, or @p x after trace.fail() for an input that does not fit.
             */
            Graph::ValueID forward(const Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p input, the shape the block keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(TraceModule<GatedFeedForward>,
                      "GatedFeedForward must satisfy the TraceModule contract");

        /**
         * @brief Builds a GatedFeedForward node from "hidden", "activation" and "use_bias".
         * @return The node, or InvalidDescription when @p inputs or a key does not fit.
         */
        [[nodiscard]] Result<std::unique_ptr<Node>> make_gated_feed_forward_node(
            ShapeSpan inputs, const Config::Value& attributes, std::string_view context) noexcept;

    } // namespace NN
} // namespace SushiAI
