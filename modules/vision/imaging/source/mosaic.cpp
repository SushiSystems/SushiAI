/**************************************************************************/
/* mosaic.cpp                                                             */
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
 * @file mosaic.cpp
 * @brief Implements the four-image mosaic: its draws, its placement and its composition.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/mosaic.hpp>

#include <algorithm>
#include <cstring>
#include <string_view>
#include <utility>

#include <SushiAI/failure/check.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Names each patch at the start of a message. */
        constexpr std::array<std::string_view, K_MOSAIC_PATCHES> K_PATCH_NAMES = {
            "apply_mosaic: patch 0", "apply_mosaic: patch 1", "apply_mosaic: patch 2",
            "apply_mosaic: patch 3"};

        /** @brief Holds one patch along one axis: what it covers, what it reads and its offset. */
        struct Span
        {
            std::int32_t canvas_first; /**< The first canvas pixel covered. */
            std::int32_t canvas_last;  /**< The canvas pixel after the last one covered. */
            std::int32_t patch_first;  /**< The first patch pixel read. */
            std::int32_t patch_last;   /**< The patch pixel after the last one read. */
            std::int32_t offset;       /**< The canvas position of the patch's first pixel. */
        };

        /** @brief Places a patch side before or after the meeting point and cuts it to a canvas. */
        [[nodiscard]] Span place_side(std::int32_t point, bool is_before_point, std::int32_t side,
                                      std::int32_t canvas) noexcept
        {
            Span span{};
            span.offset = is_before_point ? point - side : point;
            span.canvas_first = std::max(span.offset, 0);
            span.canvas_last = std::min(span.offset + side, canvas);
            span.patch_first = span.canvas_first - span.offset;
            span.patch_last = span.canvas_last - span.offset;
            return span;
        }

        /** @brief Draws the meeting point on one axis: half a side plus a whole draw below it. */
        [[nodiscard]] std::int32_t draw_meeting_point(std::int32_t side, Random& random) noexcept
        {
            return side / 2 +
                   static_cast<std::int32_t>(random.index(static_cast<std::uint32_t>(side)));
        }

        /** @brief Stops the process unless a plan holds an image size a mosaic can have. */
        void check_plan_size(const MosaicPlan& plan) noexcept
        {
            SA_FATAL_IF(!validate_mosaic_size(plan.image_size).is_ok(),
                        "apply_mosaic: the plan holds an image_size of {}x{}; a side is in [1, {}]",
                        plan.image_size.height, plan.image_size.width, K_MAX_MOSAIC_IMAGE_SIZE);
        }

        /** @brief Stops the process unless a placement copies pixels its patch and canvas hold. */
        void check_placement(const MosaicPlacement& placement, ImageSize patch, ImageSize canvas,
                             std::size_t index) noexcept
        {
            const std::int32_t rows = placement.canvas_y2 - placement.canvas_y1;
            const std::int32_t columns = placement.canvas_x2 - placement.canvas_x1;

            SA_FATAL_IF(placement.canvas_x1 < 0 || placement.canvas_y1 < 0 || rows < 0 ||
                            columns < 0 || placement.canvas_x2 > canvas.width ||
                            placement.canvas_y2 > canvas.height,
                        "{}: its rectangle [{}, {}) by [{}, {}) lies outside a canvas of {}x{}",
                        K_PATCH_NAMES[index], placement.canvas_y1, placement.canvas_y2,
                        placement.canvas_x1, placement.canvas_x2, canvas.height, canvas.width);
            SA_FATAL_IF(placement.patch_x2 - placement.patch_x1 != columns ||
                            placement.patch_y2 - placement.patch_y1 != rows,
                        "{}: it reads {}x{} pixels for {}x{} of the canvas; a mosaic resamples "
                        "nothing",
                        K_PATCH_NAMES[index], placement.patch_y2 - placement.patch_y1,
                        placement.patch_x2 - placement.patch_x1, rows, columns);
            SA_FATAL_IF(placement.patch_x1 < 0 || placement.patch_y1 < 0 ||
                            placement.patch_x2 > patch.width || placement.patch_y2 > patch.height,
                        "{}: its placement reads up to row {} and column {} of a {}x{} image",
                        K_PATCH_NAMES[index], placement.patch_y2, placement.patch_x2, patch.height,
                        patch.width);
        }

        /** @brief Copies the rectangle of one patch to its rectangle on the canvas. */
        void copy_patch(ImageView patch, const MosaicPlacement& placement, Image& canvas) noexcept
        {
            const auto channels = static_cast<std::size_t>(patch.channels());
            const std::size_t row_bytes =
                static_cast<std::size_t>(placement.canvas_x2 - placement.canvas_x1) * channels;
            const std::size_t from = static_cast<std::size_t>(placement.patch_x1) * channels;
            const std::size_t to = static_cast<std::size_t>(placement.canvas_x1) * channels;

            for (std::int32_t y = placement.canvas_y1; y < placement.canvas_y2; ++y)
                std::memcpy(canvas.row(y) + to,
                            patch.row(y - placement.canvas_y1 + placement.patch_y1) + from,
                            row_bytes);
        }
    } // namespace

    Status validate_mosaic(const MosaicSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.probability >= 0.0f && settings.probability <= 1.0f),
                   StatusCode::InvalidDescription,
                   "validate_mosaic: a probability of {} must be in [0, 1]", settings.probability);

        return Status();
    }

    Status validate_mosaic_size(ImageSize image_size) noexcept
    {
        const auto is_side = [](std::int32_t side)
        {
            return side >= 1 && side <= K_MAX_MOSAIC_IMAGE_SIZE;
        };

        SA_FAIL_IF(!is_side(image_size.height) || !is_side(image_size.width),
                   StatusCode::InvalidDescription,
                   "validate_mosaic_size: an image_size of {}x{} must have both sides in [1, {}]",
                   image_size.height, image_size.width, K_MAX_MOSAIC_IMAGE_SIZE);

        return Status();
    }

    Result<MosaicDraw> draw_mosaic(const MosaicSettings& settings, ImageSize image_size,
                                   std::size_t index, PartnerSource& partners,
                                   Random& random) noexcept
    {
        SA_TRY(validate_mosaic(settings));
        SA_TRY(validate_mosaic_size(image_size));

        MosaicDraw draw;
        draw.is_enabled = random.bernoulli(settings.probability);
        if (!draw.is_enabled)
            return draw;

        draw.partners = partners.choose(index, random);
        draw.center_x = draw_meeting_point(image_size.width, random);
        draw.center_y = draw_meeting_point(image_size.height, random);
        return draw;
    }

    Result<MosaicPlan> plan_mosaic(
        const MosaicSettings& settings, const MosaicDraw& draw, ImageSize image_size,
        const std::array<ImageSize, K_MOSAIC_PATCHES>& patch_sizes) noexcept
    {
        SA_TRY(validate_mosaic_size(image_size));
        SA_FATAL_IF(!draw.is_enabled, "plan_mosaic: the draw is not enabled");

        const ImageSize canvas = mosaic_canvas(image_size);
        SA_FATAL_IF(draw.center_x < 0 || draw.center_x > canvas.width || draw.center_y < 0 ||
                        draw.center_y > canvas.height,
                    "plan_mosaic: the centre at row {} and column {} is outside a canvas of {}x{}",
                    draw.center_y, draw.center_x, canvas.height, canvas.width);

        MosaicPlan plan;
        plan.image_size = image_size;
        plan.fill_value = settings.fill_value;

        for (std::size_t i = 0; i < K_MOSAIC_PATCHES; ++i)
        {
            SA_FAIL_IF(!is_valid_size(patch_sizes[i]), StatusCode::InvalidDescription,
                       "plan_mosaic: patch {} of {}x{} must have both sides in [1, {}]", i,
                       patch_sizes[i].height, patch_sizes[i].width, K_MAX_IMAGE_SIDE);

            const Span columns =
                place_side(draw.center_x, i % 2 == 0, patch_sizes[i].width, canvas.width);
            const Span rows =
                place_side(draw.center_y, i < 2, patch_sizes[i].height, canvas.height);
            plan.placements[i] = MosaicPlacement{
                columns.canvas_first, rows.canvas_first, columns.canvas_last, rows.canvas_last,
                columns.patch_first,  rows.patch_first,  columns.patch_last,  rows.patch_last,
                columns.offset,       rows.offset};
        }

        return plan;
    }

    Status apply_mosaic(const std::array<ImageView, K_MOSAIC_PATCHES>& patches,
                        const MosaicPlan& plan, Image& destination) noexcept
    {
        check_plan_size(plan);

        const ImageSize canvas = mosaic_canvas(plan.image_size);
        for (std::size_t i = 0; i < K_MOSAIC_PATCHES; ++i)
        {
            check_source(patches[i], destination, K_PATCH_NAMES[i]);
            SA_FAIL_IF(patches[i].channels() != patches[0].channels(),
                       StatusCode::InvalidDescription, "{} has {} channels and patch 0 has {}",
                       K_PATCH_NAMES[i], patches[i].channels(), patches[0].channels());
            check_placement(plan.placements[i], patches[i].size(), canvas, i);
        }

        destination.reset(canvas, patches[0].channels());
        destination.fill(plan.fill_value);
        for (std::size_t i = 0; i < K_MOSAIC_PATCHES; ++i)
            copy_patch(patches[i], plan.placements[i], destination);

        return Status();
    }

    Labels apply_mosaic(const std::array<Labels, K_MOSAIC_PATCHES>& labels,
                        const MosaicPlan& plan) noexcept
    {
        check_plan_size(plan);

        std::size_t count = 0;
        for (const Labels& patch : labels)
            count += patch.size();

        Labels joined;
        joined.reserve(count);
        for (std::size_t i = 0; i < K_MOSAIC_PATCHES; ++i)
        {
            const auto offset_x = static_cast<float>(plan.placements[i].offset_x);
            const auto offset_y = static_cast<float>(plan.placements[i].offset_y);
            for (std::size_t j = 0; j < labels[i].size(); ++j)
            {
                Outline outline = labels[i].outlines()[j];
                map_outline(outline, 1.0f, 1.0f, offset_x, offset_y);
                joined.add(labels[i].classes()[j],
                           translate_box(labels[i].boxes()[j], offset_x, offset_y),
                           std::move(outline));
            }
        }

        clip_labels(joined, mosaic_canvas(plan.image_size));
        remove_empty_boxes(joined);
        return joined;
    }
} // namespace SushiAI::Vision::Imaging
