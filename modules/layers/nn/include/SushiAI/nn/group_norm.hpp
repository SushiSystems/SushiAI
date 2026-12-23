/**************************************************************************/
/* group_norm.hpp                                                         */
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
 * @file group_norm.hpp
 * @brief Declares GroupNorm, which normalises each sample over groups of channels.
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
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/trace.hpp>

namespace SushiAI
{
    namespace NN
    {
        /** @brief Holds the epsilon a "groupnorm" row adds when it states none. */
        inline constexpr double K_GROUP_NORM_EPSILON = 1e-5;

        /**
         * @brief Normalises each (sample, group) of a [..., channels] value to zero mean and
         *        unit variance, then applies a per-channel gain and shift.
         */
        struct GroupNorm
        {
            int64_t channels = 0;                  /**< Extent of the last axis. */
            int64_t groups = 1;                    /**< Groups of consecutive channels. */
            double epsilon = K_GROUP_NORM_EPSILON; /**< Added to the variance. */
            Parameter weight{};                    /**< The [channels] gain, 1 at the start. */
            Parameter bias{};                      /**< The [channels] shift, 0 at the start. */

            /** @brief Lists the gain and the shift. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{field("weight", &GroupNorm::weight),
                                  field("bias", &GroupNorm::bias)};
            }

            /**
             * @brief Emits the normalised value; a half input is reduced in float32.
             * @return The value, or @p x after trace.fail() for an input that does not fit.
             */
            Graph::ValueID forward(const Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p input, the shape the layer keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(TraceModule<GroupNorm>, "GroupNorm must satisfy the TraceModule contract");

        /**
         * @brief Builds a GroupNorm node from "groups" and the optional "gn_epsilon".
         * @return The node, or InvalidDescription when @p inputs or a key does not fit.
         */
        [[nodiscard]] Result<std::unique_ptr<Node>> make_group_norm_node(
            ShapeSpan inputs, const Config::Value& attributes, std::string_view context) noexcept;

    } // namespace NN
} // namespace SushiAI
