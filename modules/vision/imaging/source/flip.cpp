/**************************************************************************/
/* flip.cpp                                                               */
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
 * @file flip.cpp
 * @brief Implements the horizontal flip: its one draw and its effect on pixels and labels.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/flip.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <SushiAI/failure/check.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Copies a row of pixels to @p to with the last pixel first. */
        void mirror_row(const std::uint8_t* from, std::int32_t width, std::int32_t channels,
                        std::uint8_t* to) noexcept
        {
            const std::uint8_t* pixel = from + static_cast<std::ptrdiff_t>(width) * channels;
            for (std::int32_t x = 0; x < width; ++x, to += channels)
            {
                pixel -= channels;
                for (std::int32_t c = 0; c < channels; ++c)
                    to[c] = pixel[c];
            }
        }
    } // namespace

    Status validate_flip(const FlipSettings& settings) noexcept
    {
        const bool is_probability = settings.probability >= 0.0f && settings.probability <= 1.0f;
        SA_FAIL_IF(!is_probability, StatusCode::InvalidDescription,
                   "validate_flip: a probability of {} must be in [0, 1]", settings.probability);

        return Status();
    }

    Result<FlipPlan> plan_flip(const FlipSettings& settings, ImageSize source,
                               Random& random) noexcept
    {
        SA_TRY(validate_flip(settings));
        SA_FAIL_IF(!is_valid_size(source), StatusCode::InvalidDescription,
                   "plan_flip: a source size of {}x{} must have both sides in [1, {}]",
                   source.height, source.width, K_MAX_IMAGE_SIDE);

        return FlipPlan{source, random.bernoulli(settings.probability)};
    }

    void apply_flip(ImageView source, const FlipPlan& plan, Image& destination) noexcept
    {
        check_source(source, destination, "apply_flip");
        SA_FATAL_IF(source.size() != plan.source,
                    "apply_flip: the plan was made for a {}x{} source and this one is {}x{}",
                    plan.source.height, plan.source.width, source.height(), source.width());

        destination.reset(source.size(), source.channels());
        if (!plan.is_flipped)
        {
            std::memcpy(destination.data(), source.data(), source.byte_count());
            return;
        }

        for (std::int32_t y = 0; y < source.height(); ++y)
            mirror_row(source.row(y), source.width(), source.channels(), destination.row(y));
    }

    Labels apply_flip(const Labels& labels, const FlipPlan& plan) noexcept
    {
        Labels mirrored = labels;
        if (!plan.is_flipped)
            return mirrored;

        const auto width = static_cast<float>(plan.source.width);
        for (std::size_t i = 0; i < mirrored.size(); ++i)
        {
            PixelBox& box = mirrored.box(i);
            const float left = width - box.x2;
            box.x2 = width - box.x1;
            box.x1 = left;

            for (Polygon& part : mirrored.outline(i))
                for (Point& point : part)
                    point.x = width - point.x;
        }

        return mirrored;
    }
} // namespace SushiAI::Vision::Imaging
