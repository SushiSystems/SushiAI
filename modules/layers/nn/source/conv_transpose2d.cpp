/**************************************************************************/
/* conv_transpose2d.cpp                                                   */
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
 * @file conv_transpose2d.cpp
 * @brief Implements ConvTranspose2d as a matrix product followed by the column fold.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/conv_transpose2d.hpp>

#include <cstdint>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>

#include "layer_factory.hpp"
#include "window_attributes.hpp"

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Lists every key a "conv_transpose2d" layer accepts. */
            constexpr std::string_view K_CONV_TRANSPOSE_KEYS[] = {
                "filters", "kernel", "stride", "padding", "dilation", "output_padding",
                "use_bias"};

            /** @brief Returns one output side of the transposed window over @p extent. */
            [[nodiscard]] std::int64_t output_side(std::int64_t extent, std::int64_t kernel,
                                                   std::int64_t stride, std::int64_t dilation,
                                                   std::int64_t pad,
                                                   std::int64_t extra) noexcept
            {
                return (extent - 1) * stride - 2 * pad + dilation * (kernel - 1) + 1 + extra;
            }
        } // namespace

        Result<Shape> ConvTranspose2d::output_shape(const Shape& input) const noexcept
        {
            SA_FAIL_IF(in_channels <= 0 || out_channels <= 0 || geometry.kernel_h <= 0 ||
                           geometry.kernel_w <= 0 || geometry.stride_h <= 0 ||
                           geometry.stride_w <= 0 || geometry.dilation_h <= 0 ||
                           geometry.dilation_w <= 0,
                       StatusCode::InvalidDescription,
                       "ConvTranspose2d({}, {}) needs positive channels, kernel, stride and "
                       "dilation",
                       in_channels, out_channels);
            SA_FAIL_IF(geometry.pad_top < 0 || geometry.pad_left < 0 || output_padding_h < 0 ||
                           output_padding_w < 0 || output_padding_h >= geometry.stride_h ||
                           output_padding_w >= geometry.stride_w,
                       StatusCode::InvalidDescription,
                       "ConvTranspose2d({}, {}) needs padding of 0 or more and an output padding "
                       "below the stride",
                       in_channels, out_channels);
            SA_FAIL_IF(input.rank() != 3 || input[2] != in_channels,
                       StatusCode::InvalidDescription,
                       "ConvTranspose2d({}, {}) needs a per-sample shape of [H, W, {}]; got {}",
                       in_channels, out_channels, in_channels, input.to_string());

            const std::int64_t height =
                output_side(input[0], geometry.kernel_h, geometry.stride_h, geometry.dilation_h,
                            geometry.pad_top, output_padding_h);
            const std::int64_t width =
                output_side(input[1], geometry.kernel_w, geometry.stride_w, geometry.dilation_w,
                            geometry.pad_left, output_padding_w);
            SA_FAIL_IF(height <= 0 || width <= 0, StatusCode::InvalidDescription,
                       "ConvTranspose2d({}, {}) pads away the whole output of {}", in_channels,
                       out_channels, input.to_string());

            return Shape{height, width, out_channels};
        }

        Graph::Traced ConvTranspose2d::forward(const Graph::GraphBuilder& builder,
                                               const Graph::Traced& input) noexcept
        {
            SA_TRY_ASSIGN(const Graph::ValueID x, input);

            // The shape and the type are held by value; declaring a parameter grows the table.
            const Shape image = builder.graph().value(x).shape;
            const DType dtype = builder.graph().value(x).dtype;
            SA_REFUSE_IF(builder, image.rank() != 4,
                         "ConvTranspose2d needs a rank-4 [N, H, W, C] input; got {}",
                         image.to_string());
            SA_TRY_ASSIGN(const Shape out, builder.observe(output_shape(
                                               Shape{image[1], image[2], image[3]})));

            const std::int64_t window = geometry.kernel_h * geometry.kernel_w;
            SA_TRY_ASSIGN(const Graph::ValueID w,
                          weight.declare(builder,
                                         Shape{in_channels, geometry.kernel_h, geometry.kernel_w,
                                               out_channels},
                                         ParameterRole::Weight, weight_init, window * in_channels,
                                         window * out_channels, "weight", dtype));
            weight.set_layout(StateLayout::KernelLast);

            const std::int64_t pixels = image[0] * image[1] * image[2];
            const Graph::Traced columns =
                builder.matmul(builder.reshape(x, Shape{pixels, in_channels}),
                               builder.reshape(w, Shape{in_channels, window * out_channels}));
            const Graph::Traced folded = builder.col2im_with_extents(
                columns, Shape{image[0], out[0], out[1], out_channels}, geometry, image[1],
                image[2]);
            if (!use_bias)
                return folded;

            SA_TRY_ASSIGN(const Graph::ValueID b,
                          bias.declare(builder, Shape{out_channels}, ParameterRole::Bias,
                                       window * in_channels, window * out_channels, "bias",
                                       dtype));

            return builder.broadcast_add(folded, b, Graph::BroadcastSide::Trailing);
        }

        Result<std::unique_ptr<Layer>> make_conv_transpose2d(const Shape& input,
                                                             const Config::Value& attributes,
                                                             std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, K_CONV_TRANSPOSE_KEYS));
            SA_FAIL_IF(input.rank() != 3, StatusCode::InvalidDescription,
                       "{} was given a per-sample input of {}, but a conv_transpose2d layer "
                       "reads a rank-3 [H, W, C] input",
                       context, input.to_string());

            SA_TRY_ASSIGN(const Detail::AxisPair kernel,
                          Detail::read_axis_pair(attributes, "kernel", context));
            SA_TRY_ASSIGN(const Detail::AxisPair stride,
                          Detail::read_axis_pair_or(attributes, "stride", context, {1, 1}));
            SA_TRY_ASSIGN(const Detail::AxisPair padding,
                          Detail::read_axis_pair_or(attributes, "padding", context, {0, 0}));
            SA_TRY_ASSIGN(const Detail::AxisPair dilation,
                          Detail::read_axis_pair_or(attributes, "dilation", context, {1, 1}));
            SA_TRY_ASSIGN(const Detail::AxisPair extra,
                          Detail::read_axis_pair_or(attributes, "output_padding", context, {0, 0}));

            ConvTranspose2d layer{};
            layer.in_channels = input[2];
            layer.geometry = Detail::make_geometry(kernel, stride, padding, dilation);
            layer.output_padding_h = extra.h;
            layer.output_padding_w = extra.w;

            const Config::SectionReader reader(attributes, context);
            SA_TRY(reader.read_required("filters", layer.out_channels));
            SA_TRY(reader.read_optional("use_bias", layer.use_bias));

            return Detail::adapt_layer(std::move(layer), input, context);
        }

    } // namespace NN
} // namespace SushiAI
