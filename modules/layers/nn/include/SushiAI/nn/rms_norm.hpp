/**************************************************************************/
/* rms_norm.hpp                                                           */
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
 * @file rms_norm.hpp
 * @brief Declares RMSNorm, which divides each row by its root mean square and applies a gain.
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
        /** @brief Holds the epsilon an "rmsnorm" row adds when it states none. */
        inline constexpr double K_RMS_NORM_EPSILON = 1e-6;

        /**
         * @brief Computes gain * x / sqrt(mean(x^2) + epsilon) over the last axis, with no bias.
         */
        struct RMSNorm
        {
            int64_t dim = 0;                     /**< Extent of the last axis. */
            double epsilon = K_RMS_NORM_EPSILON; /**< Added to the mean square. */
            Parameter weight{};                  /**< The [dim] gain, 1 at the start. */

            /** @brief Lists the gain. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{field("weight", &RMSNorm::weight)};
            }

            /**
             * @brief Emits the normalised value; a half input is reduced in float32.
             * @return The value, or @p x after trace.fail() for an input that does not fit.
             */
            Graph::ValueID forward(const Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Emits forward(): a row is normalised alone, so no cache is needed. */
            Graph::ValueID forward_incremental(const Trace& trace, Graph::ValueID x,
                                               const Shape& sample) noexcept;

            /** @brief Returns @p input, the shape the layer keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(TraceModule<RMSNorm>, "RMSNorm must satisfy the TraceModule contract");
        static_assert(IncrementalModule<RMSNorm>, "RMSNorm must have an incremental form");

        /**
         * @brief Builds an RMSNorm node from the optional "rms_epsilon", over the last axis.
         * @return The node, or InvalidDescription when @p inputs or the key does not fit.
         */
        [[nodiscard]] Result<std::unique_ptr<Node>> make_rms_norm_node(
            ShapeSpan inputs, const Config::Value& attributes, std::string_view context) noexcept;

    } // namespace NN
} // namespace SushiAI
