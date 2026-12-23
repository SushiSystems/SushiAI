/**************************************************************************/
/* conv2d.hpp                                                             */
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
 * @file conv2d.hpp
 * @brief Declares the 2-D convolution layer that traces into graph IR.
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
#include <SushiAI/nn/adapter_slot.hpp>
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

        /** @brief Convolves an NHWC activation with a bank of learnable filters. */
        struct Conv2d
        {
            /** @brief Holds the channel count of the input. */
            int64_t in_channels = 0;

            /** @brief Holds the number of filters, which is the channel count of the result. */
            int64_t out_channels = 0;

            /**
             * @brief Holds the channel groups, which divide both channel counts; 1 is dense.
             *
             * Groups equal to both counts, above 1, make a depthwise layer: its weight is
             * [kernel_h, kernel_w, channels], and it takes no trailing pad.
             */
            int64_t groups = 1;

            /** @brief Holds the window; its top and left pads apply to both sides of an axis. */
            Graph::ConvGeometry geometry{};

            /** @brief Holds the zero rows added below the input, beyond the symmetric pad. */
            int64_t trailing_pad_h = 0;

            /** @brief Holds the zero columns added right of the input, beyond the symmetric pad. */
            int64_t trailing_pad_w = 0;

            /** @brief Tells whether the layer adds a learnable bias per filter. */
            bool use_bias = true;

            /**
             * @brief Holds the value every bias element starts from; forward() reads it on the
             *        first trace only, and never without a bias.
             */
            double bias_init = 0.0;

            /**
             * @brief Whether each filter is brought to zero mean and unit deviation in the
             *        traced graph before it is applied; the stored weight keeps its own values.
             */
            bool weight_standardization = false;

            /** @brief The fill of the filters; fan-scaled unless a block states another. */
            ParameterInit weight_init = ParameterInit::fan_scaled();

            /**
             * @brief Holds the filters: [out_channels, kernel_h, kernel_w, in_channels / groups],
             *        or [kernel_h, kernel_w, channels] for a depthwise layer.
             */
            Parameter weight{};

            /** @brief Holds the [out_channels] bias; undeclared when use_bias is false. */
            Parameter bias{};

            /** @brief Holds the weight adapter a training run attaches; empty otherwise. */
            AdapterSlot adapter{};

            /** @brief Lists this layer's parameters for the generic walk. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{
                    field("weight", &Conv2d::weight),
                    field("bias", &Conv2d::bias),
                    inline_child(&Conv2d::adapter),
                };
            }

            /**
             * @brief Builds a bias-free convolution padded by kernel / 2 on every side.
             * @param kernel The square window's side; an odd side keeps H and W at stride 1.
             * @param stride The step on both axes; 2 halves an even extent under an odd kernel.
             * @return A layer with dilation 1 whose geometry output_shape() and forward() check.
             */
            [[nodiscard]] static Conv2d same_padded(int64_t in_channels, int64_t out_channels,
                                                    int64_t kernel, int64_t stride) noexcept;

            /**
             * @brief Traces the convolution, declaring its parameters on the first call.
             * @param input An NHWC [N, H, W, in_channels] value that the window fits.
             * @return The [N, out_h, out_w, out_channels] result; the failure of @p input,
             *         or InvalidDescription for an input the layer refuses.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) noexcept;

            /**
             * @brief Traces the convolution in the mode of @p trace, which its adapter reads.
             * @return The result's id; meaningless once trace.status() holds a failure.
             */
            Graph::ValueID forward(const Trace& trace, Graph::ValueID x) noexcept;

            /**
             * @brief Traces the convolution with @p offsets as its bias, in place of its own.
             * @param offsets An [out_channels] value of builder.graph().
             * @pre groups is 1.
             * @return What forward() returns.
             */
            Graph::Traced forward_with_offsets(const Graph::GraphBuilder& builder,
                                               const Graph::Traced& input,
                                               Graph::ValueID offsets) noexcept;

            /**
             * @brief Computes the per-sample shape forward() produces.
             * @param input A per-sample [H, W, in_channels] shape that the window fits.
             * @return The per-sample [out_h, out_w, out_channels] shape, or
             *         InvalidDescription for a geometry or a shape the window does not fit.
             */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(Module<Conv2d>, "Conv2d must satisfy the Module contract");

        /**
         * @brief Builds a @c Conv2d from "filters" and "kernel", with optional "stride",
         *        "padding", "dilation", "trailing_padding", "use_bias" and "groups".
         * @param input The predecessor's per-sample [H, W, C] shape; C becomes in_channels.
         * @param attributes "kernel", "stride", "padding" and "dilation" each hold an integer
         *        or a two-entry [h, w] array.
         */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_conv2d(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace NN
} // namespace SushiAI
