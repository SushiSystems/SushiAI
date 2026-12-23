/**************************************************************************/
/* max_pool2d.hpp                                                         */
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
 * @file max_pool2d.hpp
 * @brief Declares the 2-D max pooling layer that traces into graph IR.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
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

        /** @brief Takes the maximum of every window of an NHWC activation. */
        struct MaxPool2d
        {
            /** @brief Holds the window; its top and left pads apply to both sides of an axis. */
            Graph::ConvGeometry geometry{};

            /**
             * @brief Holds the rows by which the pad below the input exceeds the pad above it.
             *
             * A negative value takes rows off the pad below, so that the pad below is
             * geometry.pad_top + end_pad_h; it is at least -geometry.pad_top.
             */
            int64_t end_pad_h = 0;

            /**
             * @brief Holds the columns by which the pad right of the input exceeds the pad left
             *        of it; the rule of end_pad_h applies along the width.
             */
            int64_t end_pad_w = 0;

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

        static_assert(Module<MaxPool2d>, "MaxPool2d must satisfy the Module contract");

        /**
         * @brief Builds a @c MaxPool2d from "kernel", with optional "stride" and "padding", or
         *        "trailing_padding", or the pair "leading_padding" and "end_padding".
         * @param input The predecessor's per-sample shape; must be rank 3, [H, W, C].
         * @param attributes "stride" defaults to "kernel"; each key holds an integer or a
         *        two-entry [h, w] array.
         */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_maxpool2d(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace NN
} // namespace SushiAI
