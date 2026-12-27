/**************************************************************************/
/* letterbox.cpp                                                          */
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
 * @file letterbox.cpp
 * @brief Implements the letterbox: its plan, the padded resize and the move of the labels.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/letterbox.hpp>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <utility>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>

#include "bilinear.hpp"
#include "rounding.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Returns InvalidDescription unless a size can be that of an image. */
        [[nodiscard]] Status check_size(ImageSize size, const char* role) noexcept
        {
            SA_FAIL_IF(!is_valid_size(size), StatusCode::InvalidDescription,
                       "plan_letterbox: a {} size of {}x{} must have both sides in [1, {}]", role,
                       size.height, size.width, K_MAX_IMAGE_SIDE);

            return Status();
        }

        /** @brief Reports whether the resized image and the four paddings add up to the target. */
        [[nodiscard]] bool is_tiled(const LetterboxPlan& plan) noexcept
        {
            const bool has_no_overlap =
                plan.top >= 0 && plan.bottom >= 0 && plan.left >= 0 && plan.right >= 0;

            return has_no_overlap &&
                   plan.top + plan.resized.height + plan.bottom == plan.target.height &&
                   plan.left + plan.resized.width + plan.right == plan.target.width;
        }

        /** @brief Copies an image row by row to @p to, whose rows are @p row_stride bytes apart. */
        void copy_rows(ImageView source, std::uint8_t* to, std::size_t row_stride) noexcept
        {
            const std::size_t row_bytes =
                static_cast<std::size_t>(source.width()) * source.channels();
            for (std::int32_t y = 0; y < source.height(); ++y, to += row_stride)
                std::memcpy(to, source.row(y), row_bytes);
        }
    } // namespace

    void validate_letterbox(const LetterboxSettings&) noexcept
    {

    }

    Result<LetterboxPlan> plan_letterbox(const LetterboxSettings& settings, ImageSize source,
                                         ImageSize target) noexcept
    {
        SA_TRY(check_size(source, "source"));
        SA_TRY(check_size(target, "target"));

        LetterboxPlan plan;
        plan.source = source;
        plan.target = target;
        plan.padding_value = settings.padding_value;

        plan.ratio = std::min(static_cast<double>(target.height) / source.height,
                              static_cast<double>(target.width) / source.width);
        if (!settings.scale_up)
            plan.ratio = std::min(plan.ratio, 1.0);

        plan.resized =
            ImageSize{static_cast<std::int32_t>(Detail::round_half_up(source.height * plan.ratio)),
                      static_cast<std::int32_t>(Detail::round_half_up(source.width * plan.ratio))};
        SA_FAIL_IF(plan.resized.height == 0 || plan.resized.width == 0,
                   StatusCode::InvalidDescription,
                   "plan_letterbox: a {}x{} source in a {}x{} target rounds to {}x{}, a side of "
                   "zero pixels",
                   source.height, source.width, target.height, target.width, plan.resized.height,
                   plan.resized.width);

        const std::int32_t rows = target.height - plan.resized.height;
        const std::int32_t columns = target.width - plan.resized.width;
        plan.top = rows / 2;
        plan.bottom = rows - plan.top;
        plan.left = columns / 2;
        plan.right = columns - plan.left;

        return plan;
    }

    void apply_letterbox(ImageView source, const LetterboxPlan& plan, Image& destination) noexcept
    {
        check_source(source, destination, "apply_letterbox");
        SA_FATAL_IF(source.size() != plan.source,
                    "apply_letterbox: the plan was made for a {}x{} source and this one is {}x{}",
                    plan.source.height, plan.source.width, source.height(), source.width());
        SA_FATAL_IF(!is_tiled(plan),
                    "apply_letterbox: a {}x{} image and paddings of {}, {}, {} and {} do not tile "
                    "a {}x{} target",
                    plan.resized.height, plan.resized.width, plan.top, plan.bottom, plan.left,
                    plan.right, plan.target.height, plan.target.width);

        destination.reset(plan.target, source.channels());
        destination.fill(plan.padding_value);

        const std::size_t row_stride =
            static_cast<std::size_t>(plan.target.width) * source.channels();
        std::uint8_t* const content =
            destination.row(plan.top) + static_cast<std::size_t>(plan.left) * source.channels();

        if (plan.resized == source.size())
            copy_rows(source, content, row_stride);
        else
            Detail::resize_rows(source, plan.resized, content, row_stride);
    }

    Labels apply_letterbox(const Labels& labels, const LetterboxPlan& plan) noexcept
    {
        const auto ratio = static_cast<float>(plan.ratio);
        const auto left = static_cast<float>(plan.left);
        const auto top = static_cast<float>(plan.top);

        Labels moved;
        moved.reserve(labels.size());

        for (std::size_t i = 0; i < labels.size(); ++i)
        {
            Outline outline = labels.outlines()[i];
            map_outline(outline, ratio, ratio, left, top);
            moved.add(labels.classes()[i],
                      translate_box(scale_box(labels.boxes()[i], ratio, ratio), left, top),
                      std::move(outline));
        }

        return moved;
    }
} // namespace SushiAI::Vision::Imaging
