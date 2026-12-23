/**************************************************************************/
/* conv2d.cpp                                                             */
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
 * @file conv2d.cpp
 * @brief Implements tracing and shape inference for the 2-D convolution layer.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/conv2d.hpp>

#include <cstdint>
#include <string>
#include <utility>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/nn/weight_adapter.hpp>
#include <SushiLog/text/text_format.hpp>
#include "grouped_convolution.hpp"
#include "layer_factory.hpp"
#include "standardized_weight.hpp"
#include "trailing_window.hpp"
#include "window_attributes.hpp"

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Lists every key a "conv2d" layer accepts. */
            constexpr std::string_view K_CONV2D_KEYS[] = {
                "filters", "kernel", "stride", "padding", "dilation", "use_bias",
                "trailing_padding", "groups", "weight_standardization"};

            /** @brief Tells whether @p layer filters each channel with its own taps. */
            [[nodiscard]] bool is_depthwise(const Conv2d& layer) noexcept
            {
                return layer.groups > 1 && layer.groups == layer.in_channels &&
                       layer.groups == layer.out_channels;
            }

            /**
             * @brief Computes the extents the window of @p layer yields over @p sample.
             * @param sample A per-sample shape.
             * @return The number of window rows and of window columns, or InvalidDescription
             *         for non-positive channel counts or for anything but an
             *         [H, W, in_channels] shape that the window fits.
             */
            [[nodiscard]] Result<Graph::SpatialExtents> fit_window(const Conv2d& layer,
                                                                   const Shape& sample) noexcept
            {
                SA_FAIL_IF(layer.in_channels <= 0 || layer.out_channels <= 0,
                           StatusCode::InvalidDescription,
                           "Conv2d needs positive channel counts; got in={} out={}",
                           layer.in_channels, layer.out_channels);
                SA_FAIL_IF(layer.groups < 1 || layer.in_channels % layer.groups != 0 ||
                               layer.out_channels % layer.groups != 0,
                           StatusCode::InvalidDescription,
                           "Conv2d({}, {}) needs groups that divide both channel counts; got {}",
                           layer.in_channels, layer.out_channels, layer.groups);
                SA_FAIL_IF(is_depthwise(layer) &&
                               (layer.trailing_pad_h != 0 || layer.trailing_pad_w != 0),
                           StatusCode::InvalidDescription,
                           "Conv2d({}, {}) with {} groups is depthwise, which has no trailing "
                           "padding; got {},{}",
                           layer.in_channels, layer.out_channels, layer.groups,
                           layer.trailing_pad_h, layer.trailing_pad_w);
                SA_FAIL_IF(sample.rank() != 3 || sample[2] != layer.in_channels,
                           StatusCode::InvalidDescription,
                           "Conv2d({}, {}) needs a per-sample shape of [H, W, {}]; got {}",
                           layer.in_channels, layer.out_channels, layer.in_channels,
                           sample.to_string());

                const std::string name = SushiLog::format_text(
                    "Conv2d({}, {})", layer.in_channels, layer.out_channels);
                SA_TRY(Detail::require_trailing_pad(name, layer.trailing_pad_h,
                                                    layer.trailing_pad_w));
                return Detail::trailing_window_extents(name, sample, layer.geometry,
                                                       layer.trailing_pad_h, layer.trailing_pad_w);
            }

            /**
             * @brief Traces @p layer through its adapter, which computes the result itself.
             * @param weight The weight as the adapter's operator reads it.
             */
            [[nodiscard]] Graph::Traced trace_replaced(Conv2d& layer, const Trace& trace,
                                                       Graph::ValueID x, Graph::ValueID weight,
                                                       Graph::ValueID b,
                                                       WeightProjection project) noexcept
            {
                SA_TRY_ASSIGN(const Graph::ValueID adapted,
                              layer.adapter.apply(trace, AdaptedLayer{x, Graph::K_NO_VALUE, b,
                                                                      weight,
                                                                      layer.weight.layout(),
                                                                      std::move(project)}));
                return adapted;
            }

            /**
             * @brief Traces the depthwise form of @p layer: the taps over @p x, then the bias.
             * @param window The taps of one channel, which is both fan of the weight.
             */
            [[nodiscard]] Graph::Traced trace_depthwise(Conv2d& layer, const Trace& trace,
                                                        Graph::ValueID x, DType dtype,
                                                        int64_t window) noexcept
            {
                const Graph::GraphBuilder& builder = trace.builder();
                // Each channel reads and writes only its own taps, so both fans are the window.
                SA_TRY_ASSIGN(const Graph::ValueID w,
                              layer.weight.declare(builder,
                                                   Shape{layer.geometry.kernel_h,
                                                         layer.geometry.kernel_w,
                                                         layer.in_channels},
                                                   ParameterRole::Weight, layer.weight_init,
                                                   window, window, "weight", dtype));
                layer.weight.set_layout(StateLayout::DepthwiseKernelLast);
                if (layer.adapter.attached())
                {
                    Graph::ValueID b = Graph::K_NO_VALUE;
                    if (layer.use_bias)
                    {
                        SA_TRY_ASSIGN(b, layer.bias.declare(
                                             builder, Shape{layer.out_channels},
                                             ParameterRole::Bias,
                                             ParameterInit::constant_value(layer.bias_init),
                                             window, window, "bias", dtype));
                    }
                    return trace_replaced(layer, trace, x, w, b,
                                          [&builder, &layer](Graph::ValueID image,
                                                             Graph::ValueID taps)
                    {
                        return builder.depthwise_conv2d(image, taps, layer.geometry);
                    });
                }

                const Graph::Traced taps =
                    layer.weight_standardization
                        ? Detail::trace_standardized_weight(builder, w, Shape{layer.in_channels},
                                                            Graph::BroadcastSide::Trailing, window)
                        : Graph::Traced(w);
                SA_TRY_ASSIGN(const Graph::ValueID filtered,
                              builder.depthwise_conv2d(x, taps, layer.geometry));
                if (!layer.use_bias)
                    return filtered;

                SA_TRY_ASSIGN(const Graph::ValueID b,
                              layer.bias.declare(builder, Shape{layer.out_channels},
                                                 ParameterRole::Bias,
                                                 ParameterInit::constant_value(layer.bias_init),
                                                 window, window, "bias", dtype));
                return builder.broadcast_add(filtered, b, Graph::BroadcastSide::Trailing);
            }

            /**
             * @brief Traces @p layer over @p input.
             * @param offsets The bias to add, or K_NO_VALUE for the layer's own, if it has one.
             */
            [[nodiscard]] Graph::Traced trace_adapted(Conv2d& layer, const Trace& trace,
                                                      Graph::ValueID x, Graph::ValueID filters,
                                                      Graph::ValueID b,
                                                      const Graph::SpatialExtents& out) noexcept
            {
                const Graph::GraphBuilder& builder = trace.builder();
                const WeightProjection project = [&builder, &layer, &out](Graph::ValueID image,
                                                                          Graph::ValueID weight)
                {
                    if (layer.groups > 1)
                        return Detail::trace_grouped_convolution(
                            builder, image, weight, Graph::K_NO_VALUE, layer.geometry,
                            out.height, out.width, layer.groups);
                    return builder.conv2d_with_extents(image, weight, Graph::K_NO_VALUE,
                                                       layer.geometry, out.height, out.width);
                };
                if (layer.adapter.replaces_output())
                    return trace_replaced(layer, trace, x, filters, b, project);

                SA_TRY_ASSIGN(const Graph::ValueID plain,
                              builder.conv2d_with_extents(x, filters, b, layer.geometry,
                                                          out.height, out.width));
                SA_TRY_ASSIGN(const Graph::ValueID adapted,
                              layer.adapter.apply(trace,
                                                  AdaptedLayer{x, plain, b, filters,
                                                               layer.weight.layout(), project}));
                return adapted;
            }

            [[nodiscard]] Graph::Traced trace_convolution(Conv2d& layer, const Trace& trace,
                                                          const Graph::Traced& input,
                                                          Graph::ValueID offsets) noexcept
            {
                const Graph::GraphBuilder& builder = trace.builder();
                SA_TRY_ASSIGN(const Graph::ValueID x, input);

                // The shape and the type are held by value; declaring a parameter grows the table.
                const Shape image = builder.graph().value(x).shape;
                const DType dtype = builder.graph().value(x).dtype;

                SA_REFUSE_IF(builder, image.rank() != 4,
                             "Conv2d({}, {}) needs a rank-4 [N, H, W, {}] input; got {}",
                             layer.in_channels, layer.out_channels, layer.in_channels,
                             image.to_string());
                SA_REFUSE_IF(builder, builder.graph().value(x).layout != Graph::TensorLayout::NHWC,
                             "Conv2d needs an NHWC input; got {} tagged NCHW. Cross with "
                             "layout_convert first (CV-3).",
                             image.to_string());
                SA_TRY_ASSIGN(const Graph::SpatialExtents out,
                              builder.observe(fit_window(layer,
                                                         Shape{image[1], image[2], image[3]})));

                SA_REFUSE_IF(builder,
                             layer.adapter.attached() &&
                                 (layer.weight_standardization ||
                                  (layer.groups != 1 && !layer.adapter.replaces_output())),
                             "Conv2d({}, {}) takes a low-rank adapter only with one group, and "
                             "no adapter with weight standardisation",
                             layer.in_channels, layer.out_channels);

                const int64_t window = layer.geometry.kernel_h * layer.geometry.kernel_w;
                if (is_depthwise(layer))
                    return trace_depthwise(layer, trace, x, dtype, window);

                const int64_t group_inputs = layer.in_channels / layer.groups;
                const int64_t fan_in = window * group_inputs;
                const int64_t fan_out = window * layer.out_channels / layer.groups;

                SA_TRY_ASSIGN(const Graph::ValueID w,
                              layer.weight.declare(builder,
                                                   Shape{layer.out_channels, layer.geometry.kernel_h,
                                                         layer.geometry.kernel_w, group_inputs},
                                                   ParameterRole::Weight, layer.weight_init,
                                                   fan_in, fan_out, "weight", dtype));
                layer.weight.set_layout(StateLayout::KernelLast);

                Graph::ValueID b = offsets;
                if (offsets == Graph::K_NO_VALUE && layer.use_bias)
                {
                    SA_TRY_ASSIGN(b, layer.bias.declare(builder, Shape{layer.out_channels},
                                                        ParameterRole::Bias,
                                                        ParameterInit::constant_value(layer.bias_init),
                                                        fan_in, fan_out, "bias", dtype));
                }

                Graph::ValueID filters = w;
                if (layer.weight_standardization)
                {
                    SA_TRY_ASSIGN(filters, Detail::trace_standardized_weight(
                                               builder, w, Shape{layer.out_channels},
                                               Graph::BroadcastSide::Leading, fan_in));
                }

                if (layer.adapter.attached())
                    return trace_adapted(layer, trace, x, filters, b, out);

                if (layer.groups > 1)
                    return Detail::trace_grouped_convolution(builder, x, filters, b, layer.geometry,
                                                             out.height, out.width, layer.groups);

                return builder.conv2d_with_extents(x, filters, b, layer.geometry, out.height,
                                                   out.width);
            }
        } // namespace

        Conv2d Conv2d::same_padded(int64_t in_channels, int64_t out_channels, int64_t kernel,
                                   int64_t stride) noexcept
        {
            Conv2d layer;
            layer.in_channels = in_channels;
            layer.out_channels = out_channels;
            layer.geometry.kernel_h = kernel;
            layer.geometry.kernel_w = kernel;
            layer.geometry.stride_h = stride;
            layer.geometry.stride_w = stride;
            layer.geometry.pad_top = kernel / 2;
            layer.geometry.pad_left = kernel / 2;
            layer.use_bias = false;

            return layer;
        }

        Graph::Traced Conv2d::forward(const Graph::GraphBuilder& builder,
                                      const Graph::Traced& input) noexcept
        {
            return trace_convolution(*this, Trace::evaluation(builder), input,
                                     Graph::K_NO_VALUE);
        }

        Graph::ValueID Conv2d::forward(const Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_convolution(*this, trace, x, Graph::K_NO_VALUE), x);
        }

        Graph::Traced Conv2d::forward_with_offsets(const Graph::GraphBuilder& builder,
                                                   const Graph::Traced& input,
                                                   Graph::ValueID offsets) noexcept
        {
            return trace_convolution(*this, Trace::evaluation(builder), input, offsets);
        }

        Result<Shape> Conv2d::output_shape(const Shape& input) const noexcept
        {
            SA_TRY_ASSIGN(const Graph::SpatialExtents out, fit_window(*this, input));

            return Shape{out.height, out.width, out_channels};
        }

        Result<std::unique_ptr<Layer>> make_conv2d(const Shape& input,
                                                   const Config::Value& attributes,
                                                   std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, K_CONV2D_KEYS));

            SA_FAIL_IF(input.rank() != 3, StatusCode::InvalidDescription,
                       "{} was given a per-sample input of {}, but a conv2d layer reads its "
                       "input channels from a rank-3 [H, W, C] input; put an 'unflatten' layer "
                       "before it",
                       context, input.to_string());

            SA_TRY_ASSIGN(const Detail::AxisPair kernel,
                          Detail::read_axis_pair(attributes, "kernel", context));
            SA_TRY_ASSIGN(const Detail::AxisPair stride,
                          Detail::read_axis_pair_or(attributes, "stride", context, {1, 1}));
            SA_TRY_ASSIGN(const Detail::AxisPair padding,
                          Detail::read_axis_pair_or(attributes, "padding", context, {0, 0}));
            SA_TRY_ASSIGN(const Detail::AxisPair dilation,
                          Detail::read_axis_pair_or(attributes, "dilation", context, {1, 1}));
            SA_TRY_ASSIGN(const Detail::AxisPair trailing,
                          Detail::read_axis_pair_or(attributes, "trailing_padding", context, {0, 0}));

            Conv2d layer{};
            layer.in_channels = input[2];
            layer.geometry = Detail::make_geometry(kernel, stride, padding, dilation);
            layer.trailing_pad_h = trailing.h;
            layer.trailing_pad_w = trailing.w;

            const Config::SectionReader reader(attributes, context);
            SA_TRY(reader.read_required("filters", layer.out_channels));
            SA_TRY(reader.read_optional("use_bias", layer.use_bias));
            SA_TRY(reader.read_optional("groups", layer.groups));
            SA_TRY(reader.read_optional("weight_standardization", layer.weight_standardization));

            return Detail::adapt_layer(std::move(layer), input, context);
        }

    } // namespace NN
} // namespace SushiAI
