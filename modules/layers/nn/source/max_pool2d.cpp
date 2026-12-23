/**************************************************************************/
/* max_pool2d.cpp                                                         */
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
 * @file max_pool2d.cpp
 * @brief Implements tracing and shape inference for the 2-D max pooling layer.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/max_pool2d.hpp>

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
            /** @brief Lists every key a "maxpool2d" layer accepts. */
            constexpr std::string_view K_MAXPOOL2D_KEYS[] = {
                "kernel", "stride", "padding", "trailing_padding", "leading_padding",
                "end_padding"};

            /**
             * @brief Reads the leading and end paddings of a max-pooling row into @p layer.
             * @return InvalidDescription for one of the two keys alone, for either beside
             *         "padding" or "trailing_padding", and for a pad below zero.
             */
            Status read_end_paddings(const Config::Value& attributes, std::string_view context,
                                     MaxPool2d& layer)
            {
                const bool has_leading = attributes.has("leading_padding");
                const bool has_end = attributes.has("end_padding");
                if (!has_leading && !has_end)
                    return Status();

                SA_FAIL_IF(has_leading != has_end, StatusCode::InvalidDescription,
                           "{} states one of 'leading_padding' and 'end_padding'; it needs both "
                           "or neither",
                           context);
                SA_FAIL_IF(attributes.has("padding") || attributes.has("trailing_padding"),
                           StatusCode::InvalidDescription,
                           "{} states 'leading_padding' and 'end_padding' beside 'padding' or "
                           "'trailing_padding'; it takes one form of the two",
                           context);

                SA_TRY_ASSIGN(const Detail::AxisPair leading,
                              Detail::read_axis_pair(attributes, "leading_padding", context));
                SA_TRY_ASSIGN(const Detail::AxisPair end,
                              Detail::read_axis_pair(attributes, "end_padding", context));
                SA_FAIL_IF(leading.h < 0 || leading.w < 0 || end.h < 0 || end.w < 0,
                           StatusCode::InvalidDescription,
                           "{} needs 'leading_padding' and 'end_padding' of 0 or more; got {},{} "
                           "and {},{}",
                           context, leading.h, leading.w, end.h, end.w);

                layer.geometry.pad_top = leading.h;
                layer.geometry.pad_left = leading.w;
                layer.end_pad_h = end.h - leading.h;
                layer.end_pad_w = end.w - leading.w;
                return Status();
            }

            /**
             * @brief Computes the extents the window of @p layer yields over @p sample.
             * @param sample A per-sample shape.
             * @return The number of window rows and of window columns, or InvalidDescription
             *         for anything but an [H, W, C] shape that the window fits.
             */
            [[nodiscard]] Result<Graph::SpatialExtents> fit_window(const MaxPool2d& layer,
                                                                   const Shape& sample) noexcept
            {
                return Detail::trailing_window_extents("MaxPool2d", sample, layer.geometry,
                                                       layer.end_pad_h, layer.end_pad_w);
            }
        } // namespace

        Graph::Traced MaxPool2d::forward(const Graph::GraphBuilder& builder,
                                         const Graph::Traced& input) const noexcept
        {
            SA_TRY_ASSIGN(const Graph::ValueID x, input);

            const Shape& image = builder.graph().value(x).shape;
            SA_REFUSE_IF(builder, image.rank() != 4,
                         "MaxPool2d needs a rank-4 [N, H, W, C] input; got {}",
                         image.to_string());

            // Only NHWC reaches the fit; the emitter refuses any other layout first.
            if (builder.graph().value(x).layout != Graph::TensorLayout::NHWC)
            {
                SA_TRY_ASSIGN(const Graph::PoolResult pooled, builder.maxpool2d(x, geometry));
                return pooled.output;
            }

            const Shape sample{image[1], image[2], image[3]};
            SA_TRY_ASSIGN(const Graph::SpatialExtents out,
                          builder.observe(fit_window(*this, sample)));
            SA_TRY_ASSIGN(const Graph::PoolResult pooled,
                          builder.maxpool2d_with_extents(x, geometry, out.height, out.width));
            return pooled.output;
        }

        Result<Shape> MaxPool2d::output_shape(const Shape& input) const noexcept
        {
            SA_TRY_ASSIGN(const Graph::SpatialExtents out, fit_window(*this, input));

            return Shape{out.height, out.width, input[2]};
        }

        Result<std::unique_ptr<Layer>> make_maxpool2d(const Shape& input,
                                                      const Config::Value& attributes,
                                                      std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, K_MAXPOOL2D_KEYS));

            SA_TRY_ASSIGN(const Graph::ConvGeometry window,
                          Detail::read_pool_geometry(attributes, context));
            MaxPool2d layer{window};
            SA_TRY_ASSIGN(const Detail::AxisPair trailing,
                          Detail::read_axis_pair_or(attributes, "trailing_padding", context, {0, 0}));
            SA_TRY(SA_ANNOTATE(Detail::require_trailing_pad("MaxPool2d", trailing.h, trailing.w), "{}",
                               context));
            layer.end_pad_h = trailing.h;
            layer.end_pad_w = trailing.w;
            SA_TRY(read_end_paddings(attributes, context, layer));

            return Detail::adapt_layer(std::move(layer), input, context);
        }

    } // namespace NN
} // namespace SushiAI
