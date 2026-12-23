/**************************************************************************/
/* rot90_transform.cpp                                                    */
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
 * @file rot90_transform.cpp
 * @brief Implements the quarter turns of pixels, mask and labels.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/rot90_transform.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "label_mapping.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Turns an image by @p turns quarter turns counter-clockwise, 1 to 3. */
        void turn(ImageView source, std::uint32_t turns, Image& destination) noexcept
        {
            const std::int32_t height = source.height();
            const std::int32_t width = source.width();
            const std::int32_t channels = source.channels();
            const ImageSize size = turns == 2 ? source.size() : ImageSize{width, height};
            destination.reset(size, channels);

            for (std::int32_t y = 0; y < size.height; ++y)
            {
                std::uint8_t* out = destination.row(y);
                for (std::int32_t x = 0; x < size.width; ++x)
                {
                    std::int32_t row = y;
                    std::int32_t column = x;
                    if (turns == 1)
                    {
                        row = x;
                        column = width - 1 - y;
                    }
                    else if (turns == 2)
                    {
                        row = height - 1 - y;
                        column = width - 1 - x;
                    }
                    else
                    {
                        row = height - 1 - x;
                        column = y;
                    }

                    const std::uint8_t* in = source.row(row) + column * channels;
                    for (std::int32_t c = 0; c < channels; ++c)
                        *out++ = in[c];
                }
            }
        }
    } // namespace

    Result<std::unique_ptr<Rot90Transform>> Rot90Transform::make() noexcept
    {
        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, []()
        {
            return std::unique_ptr<Rot90Transform>(new Rot90Transform());
        });
    }

    Status Rot90Transform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        const std::uint32_t turns = random.index(4);
        if (turns == 0)
            return Status();

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            const auto width = static_cast<float>(canvas.image.width());
            const auto height = static_cast<float>(canvas.image.height());

            turn(canvas.image.view(), turns, image_);
            std::swap(canvas.image, image_);
            if (canvas.mask != nullptr)
            {
                turn(canvas.mask->view(), turns, mask_);
                std::swap(*canvas.mask, mask_);
            }

            canvas.labels = Detail::map_labels(
                canvas.labels,
                [turns, width, height](const Point& p)
                {
                    if (turns == 1)
                        return Point{p.y, width - p.x};
                    if (turns == 2)
                        return Point{width - p.x, height - p.y};
                    return Point{height - p.y, p.x};
                },
                canvas.image.size(), Detail::exact_remap_filter());
            return Status();
        });
    }
    Status Rot90Transform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
