/**************************************************************************/
/* squeeze_excite.hpp                                                     */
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
 * @file squeeze_excite.hpp
 * @brief Declares SqueezeExcite, the channel gate computed from the pooled feature map.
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
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        /** @brief Multiplies a feature map by a sigmoid gate of each channel's mean. */
        struct SqueezeExcite
        {
            NN::Linear reduce{}; /**< channels to the squeezed width. */
            NN::Linear expand{}; /**< Back to channels. */

            /** @brief Builds a gate of no width, which no input fits. */
            SqueezeExcite() = default;

            /**
             * @brief Describes the gate over @p channels squeezed to @p squeezed.
             * @pre Both are positive.
             */
            SqueezeExcite(std::int64_t channels, std::int64_t squeezed) noexcept;

            /** @brief Lists the two layers. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{NN::child("fc1", &SqueezeExcite::reduce),
                                  NN::child("fc2", &SqueezeExcite::expand)};
            }

            /** @brief Traces the gate over the [N, H, W, C] @p x. */
            Graph::ValueID forward(const NN::Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns the [H, W, C] @p input, which the gate keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(NN::TraceModule<SqueezeExcite>,
                      "SqueezeExcite must satisfy the TraceModule contract");

        /** @brief Builds a "squeeze_excite" row, with an optional "reduction". */
        [[nodiscard]] Result<std::unique_ptr<NN::Node>> make_squeeze_excite_node(
            NN::ShapeSpan inputs, const Config::Value& attributes,
            std::string_view context) noexcept;
    } // namespace Vision::Blocks
} // namespace SushiAI
