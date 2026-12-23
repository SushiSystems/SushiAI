/**************************************************************************/
/* vertical_flip_transform.cpp                                            */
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
 * @file vertical_flip_transform.cpp
 * @brief Implements the vertical flip of pixels, mask and labels.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/vertical_flip_transform.hpp>

#include <cstring>
#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "label_mapping.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Copies the rows of an image in reverse order. */
        void mirror_rows(ImageView source, Image& destination) noexcept
        {
            destination.reset(source.size(), source.channels());
            for (std::int32_t y = 0; y < source.height(); ++y)
            {
                std::memcpy(destination.row(y), source.row(source.height() - 1 - y),
                            source.row_bytes());
            }
        }
    } // namespace

    Result<std::unique_ptr<VerticalFlipTransform>> VerticalFlipTransform::make(
        float probability) noexcept
    {
        SA_FAIL_IF(!(probability >= 0.0f && probability <= 1.0f), StatusCode::InvalidDescription,
                   "VerticalFlip: a probability of {} is outside [0, 1]", probability);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<VerticalFlipTransform>(new VerticalFlipTransform(probability));
        });
    }

    Status VerticalFlipTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        if (!random.bernoulli(probability_))
            return Status();

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            const ImageSize size = canvas.image.size();
            mirror_rows(canvas.image.view(), image_);
            std::swap(canvas.image, image_);

            if (canvas.mask != nullptr)
            {
                mirror_rows(canvas.mask->view(), mask_);
                std::swap(*canvas.mask, mask_);
            }

            const auto height = static_cast<float>(size.height);
            canvas.labels = Detail::map_labels(
                canvas.labels,
                [height](const Point& point) { return Point{point.x, height - point.y}; }, size,
                Detail::exact_remap_filter());
            return Status();
        });
    }
    Status VerticalFlipTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
