/**************************************************************************/
/* avg_pool2d.hpp                                                         */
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
 * @file avg_pool2d.hpp
 * @brief Declares the 2-D average pooling layer that traces into graph IR.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>
#include <tuple>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/module.hpp>

namespace SushiAI
{
    namespace Config
    {
        class Value;
    } // namespace Config

    namespace NN
    {
        class Layer;

        /** @brief Averages every window of an NHWC image, dividing by the full window area. */
        struct AvgPool2d
        {
            /** @brief Holds the window; its top and left pads apply to both sides of an axis. */
            Graph::ConvGeometry geometry{};

            /** @brief Holds the zero rows added below the input, beyond the symmetric pad. */
            int64_t trailing_pad_h = 0;

            /** @brief Holds the zero columns added right of the input, beyond the symmetric pad. */
            int64_t trailing_pad_w = 0;

            /** @brief Lists this layer's parameters, of which there are none. */
            static constexpr auto fields() noexcept
            {
                return std::tuple<>{};
            }

            /**
             * @brief Traces the pooling node.
             * @param input An NHWC [N, H, W, C] value that the window fits.
             * @return The pooled [N, out_h, out_w, C] value; the failure of @p input,
             *         or InvalidDescription for an input the layer refuses.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) const noexcept;

            /**
             * @brief Computes the per-sample shape forward() produces.
             * @param input A per-sample [H, W, C] shape that the window fits.
             * @return The per-sample [out_h, out_w, C] shape, or InvalidDescription for
             *         a geometry or a shape the window does not fit.
             */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(Module<AvgPool2d>, "AvgPool2d must satisfy the Module contract");

        /**
         * @brief Builds an @c AvgPool2d from "kernel", with optional "stride" and "padding".
         * @param input The predecessor's per-sample shape; must be rank 3, [H, W, C].
         * @param attributes "stride" defaults to "kernel"; each key holds an integer or a
         *        two-entry [h, w] array.
         */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_avgpool2d(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace NN
} // namespace SushiAI
