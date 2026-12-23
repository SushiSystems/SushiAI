/**************************************************************************/
/* conv_transpose2d.hpp                                                   */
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
 * @file conv_transpose2d.hpp
 * @brief Declares ConvTranspose2d, the strided transposed convolution of an NHWC map.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <tuple>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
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

        /**
         * @brief Spreads each input pixel over a window of the output and sums the overlaps:
         *        the adjoint of a convolution with the same geometry.
         *
         * An output side is (H - 1) * stride - 2 * pad + dilation * (kernel - 1) + 1 +
         * output_padding.
         */
        struct ConvTranspose2d
        {
            int64_t in_channels = 0;        /**< Channels read. */
            int64_t out_channels = 0;       /**< Channels written. */
            Graph::ConvGeometry geometry{}; /**< The window of the adjoint convolution. */
            int64_t output_padding_h = 0;   /**< Extra output rows, below the stride. */
            int64_t output_padding_w = 0;   /**< Extra output columns, below the stride. */
            bool use_bias = true;           /**< Whether a per-channel bias is added. */

            /** @brief The fill of the filters. */
            ParameterInit weight_init = ParameterInit::fan_scaled();

            Parameter weight{}; /**< [in_channels, kernel_h, kernel_w, out_channels]. */
            Parameter bias{};   /**< [out_channels]; undeclared when use_bias is false. */

            /** @brief Lists the filters and the bias. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{field("weight", &ConvTranspose2d::weight),
                                  field("bias", &ConvTranspose2d::bias)};
            }

            /**
             * @brief Traces the transposed convolution of an [N, H, W, in_channels] value.
             * @return The [N, out_h, out_w, out_channels] value, or the refusal.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) noexcept;

            /** @brief Returns the per-sample output of an [H, W, in_channels] sample. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(Module<ConvTranspose2d>, "ConvTranspose2d must satisfy the Module contract");

        /**
         * @brief Builds a @c ConvTranspose2d from "filters" and "kernel", with optional
         *        "stride", "padding", "dilation", "output_padding" and "use_bias".
         * @param input The predecessor's per-sample [H, W, C] shape; C becomes in_channels.
         */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_conv_transpose2d(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace NN
} // namespace SushiAI
