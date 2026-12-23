/**************************************************************************/
/* aspect_pad_transform.cpp                                               */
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
 * @file aspect_pad_transform.cpp
 * @brief Implements the fit and the padding of pixels, mask and labels.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/aspect_pad_transform.hpp>

#include <algorithm>
#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/resize.hpp>

#include "label_mapping.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Places an image on a canvas of @p size at (left, top), filled around. */
        void place(ImageView source, ImageSize size, std::int32_t left, std::int32_t top,
                   std::uint8_t fill, bool replicate, Image& destination) noexcept
        {
            const std::int32_t channels = source.channels();
            destination.reset(size, channels);

            for (std::int32_t y = 0; y < size.height; ++y)
            {
                std::uint8_t* out = destination.row(y);
                const std::int32_t sy = y - top;
                const bool is_row_inside = sy >= 0 && sy < source.height();

                for (std::int32_t x = 0; x < size.width; ++x)
                {
                    const std::int32_t sx = x - left;
                    const bool is_inside = is_row_inside && sx >= 0 && sx < source.width();
                    if (!is_inside && !replicate)
                    {
                        for (std::int32_t c = 0; c < channels; ++c)
                            *out++ = fill;
                        continue;
                    }

                    const std::uint8_t* in =
                        source.row(std::clamp(sy, 0, source.height() - 1)) +
                        std::clamp(sx, 0, source.width() - 1) * channels;
                    for (std::int32_t c = 0; c < channels; ++c)
                        *out++ = in[c];
                }
            }
        }
    } // namespace

    Result<std::unique_ptr<AspectPadTransform>> AspectPadTransform::make(
        const AspectPadSettings& settings, ImageSize output) noexcept
    {
        SA_FAIL_IF(!is_valid_size(output), StatusCode::InvalidDescription,
                   "AspectPad: an output size of {}x{} is outside [1, {}]", output.height,
                   output.width, K_MAX_IMAGE_SIDE);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<AspectPadTransform>(new AspectPadTransform(settings, output));
        });
    }

    Status AspectPadTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        const ImageSize source = canvas.image.size();
        ImageSize fitted = fit_within(source, output_);
        if (!settings_.scale_up && source.height <= output_.height &&
            source.width <= output_.width)
            fitted = source;

        const std::int32_t room_x = output_.width - fitted.width;
        const std::int32_t room_y = output_.height - fitted.height;
        std::int32_t left = room_x / 2;
        std::int32_t top = room_y / 2;
        if (settings_.random_position)
        {
            left = static_cast<std::int32_t>(random.index(static_cast<std::uint32_t>(room_x + 1)));
            top = static_cast<std::int32_t>(random.index(static_cast<std::uint32_t>(room_y + 1)));
        }

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            SA_TRY(resize_bilinear(canvas.image.view(), fitted, resized_));
            place(resized_.view(), output_, left, top, settings_.fill_value, settings_.replicate,
                  image_);
            std::swap(canvas.image, image_);

            if (canvas.mask != nullptr)
            {
                resize_nearest(canvas.mask->view(), fitted, mask_resized_);
                place(mask_resized_.view(), output_, left, top, canvas.mask_void_value, false,
                      mask_);
                std::swap(*canvas.mask, mask_);
            }

            const float scale_x = static_cast<float>(fitted.width) / source.width;
            const float scale_y = static_cast<float>(fitted.height) / source.height;
            Detail::MappedFilter filter = Detail::exact_remap_filter();
            filter.scale_x = scale_x;
            filter.scale_y = scale_y;
            canvas.labels = Detail::map_labels(
                canvas.labels,
                [=](const Point& point)
                {
                    return Point{point.x * scale_x + static_cast<float>(left),
                                 point.y * scale_y + static_cast<float>(top)};
                },
                output_, filter);
            return Status();
        });
    }
    Status AspectPadTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
