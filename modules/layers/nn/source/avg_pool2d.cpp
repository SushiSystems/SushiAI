/**************************************************************************/
/* avg_pool2d.cpp                                                         */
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
 * @file avg_pool2d.cpp
 * @brief Implements tracing and shape inference for the 2-D average pooling layer.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/avg_pool2d.hpp>

#include <SushiAI/failure/status.hpp>
#include "layer_factory.hpp"
#include "trailing_window.hpp"
#include "window_attributes.hpp"

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Lists every key an "avgpool2d" layer accepts. */
            constexpr std::string_view K_AVGPOOL2D_KEYS[] = {
                "kernel", "stride", "padding", "trailing_padding"};

            /**
             * @brief Computes the extents the window of @p layer yields over @p sample.
             * @param sample A per-sample shape.
             * @return The number of window rows and of window columns, or InvalidDescription
             *         for anything but an [H, W, C] shape that the window fits.
             */
            [[nodiscard]] Result<Graph::SpatialExtents> fit_window(const AvgPool2d& layer,
                                                                   const Shape& sample) noexcept
            {
                SA_TRY(Detail::require_trailing_pad("AvgPool2d", layer.trailing_pad_h,
                                                    layer.trailing_pad_w));
                return Detail::trailing_window_extents("AvgPool2d", sample, layer.geometry,
                                                       layer.trailing_pad_h, layer.trailing_pad_w);
            }
        } // namespace

        Graph::Traced AvgPool2d::forward(const Graph::GraphBuilder& builder,
                                         const Graph::Traced& input) const noexcept
        {
            SA_TRY_ASSIGN(const Graph::ValueID x, input);

            const Shape& image = builder.graph().value(x).shape;
            SA_REFUSE_IF(builder, image.rank() != 4,
                         "AvgPool2d needs a rank-4 [N, H, W, C] input; got {}",
                         image.to_string());

            // Axes 1 and 2 hold H and W under NHWC only; the emitter refuses any other layout.
            if (builder.graph().value(x).layout != Graph::TensorLayout::NHWC)
                return builder.avgpool2d(x, geometry);

            SA_TRY_ASSIGN(const Graph::SpatialExtents out,
                          builder.observe(fit_window(*this, Shape{image[1], image[2], image[3]})));
            return builder.avgpool2d_with_extents(x, geometry, out.height, out.width);
        }

        Result<Shape> AvgPool2d::output_shape(const Shape& input) const noexcept
        {
            SA_TRY_ASSIGN(const Graph::SpatialExtents out, fit_window(*this, input));

            return Shape{out.height, out.width, input[2]};
        }

        Result<std::unique_ptr<Layer>> make_avgpool2d(const Shape& input,
                                                      const Config::Value& attributes,
                                                      std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, K_AVGPOOL2D_KEYS));

            SA_TRY_ASSIGN(const Graph::ConvGeometry window,
                          Detail::read_pool_geometry(attributes, context));
            AvgPool2d layer{window};
            SA_TRY_ASSIGN(const Detail::AxisPair trailing,
                          Detail::read_axis_pair_or(attributes, "trailing_padding", context, {0, 0}));
            layer.trailing_pad_h = trailing.h;
            layer.trailing_pad_w = trailing.w;

            return Detail::adapt_layer(std::move(layer), input, context);
        }

    } // namespace NN
} // namespace SushiAI
