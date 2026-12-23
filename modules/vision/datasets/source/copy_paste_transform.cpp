/**************************************************************************/
/* copy_paste_transform.cpp                                               */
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
 * @file copy_paste_transform.cpp
 * @brief Implements the selection, the occlusion test and the composite of pasted objects.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/datasets/copy_paste_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string_view>
#include <utility>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/vision/imaging/polygon.hpp>
#include <SushiAI/vision/segment/rasterise_outlines.hpp>

#include "disk.hpp"

namespace SushiAI::Vision::Datasets
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_PASTE = "CopyPasteTransform";

        /** @brief Rasterises one outline as 1 on 0. */
        [[nodiscard]] Status rasterise_one(const Imaging::Outline& outline,
                                           Imaging::ImageSize size, Imaging::Image& mask)
        {
            const Segment::ClassOutline one{
                1, SushiRuntime::span<const Imaging::Polygon>(outline.data(), outline.size())};
            return Segment::rasterise_outlines(
                SushiRuntime::span<const Segment::ClassOutline>(&one, 1), size, 0, mask);
        }

        /** @brief Mirrors an image left to right in place. */
        void mirror(Imaging::Image& image) noexcept
        {
            const std::int32_t channels = image.channels();
            for (std::int32_t y = 0; y < image.height(); ++y)
            {
                std::uint8_t* const row = image.row(y);
                for (std::int32_t x = 0, o = image.width() - 1; x < o; ++x, --o)
                    std::swap_ranges(row + x * channels, row + (x + 1) * channels,
                                     row + o * channels);
            }
        }

        /** @brief Copies the pixels of @p source that @p cover marks, moved by the offset. */
        void composite(const Imaging::Image& source, const Imaging::Image& cover,
                       std::int32_t left, std::int32_t top, Imaging::Image& canvas) noexcept
        {
            const std::int32_t channels = canvas.channels();
            for (std::int32_t y = 0; y < source.height(); ++y)
            {
                const std::uint8_t* const marked = cover.row(top + y) + left;
                const std::uint8_t* const in = source.row(y);
                std::uint8_t* const out = canvas.row(top + y) + left * channels;
                for (std::int32_t x = 0; x < source.width(); ++x)
                {
                    if (marked[x] != 0)
                        std::memcpy(out + x * channels, in + x * channels,
                                    static_cast<std::size_t>(channels));
                }
            }
        }
    } // namespace

    Result<std::unique_ptr<CopyPasteTransform>> CopyPasteTransform::make(
        const CopyPasteSettings& settings) noexcept
    {
        const auto is_fraction = [](float value) { return value >= 0.0f && value <= 1.0f; };
        SA_FAIL_IF(!is_fraction(settings.object_probability) ||
                       !is_fraction(settings.min_visibility) ||
                       !is_fraction(settings.flip_probability),
                   StatusCode::InvalidDescription,
                   "{}: probabilities {} and {} and a visibility of {} are each in [0, 1]",
                   K_PASTE, settings.object_probability, settings.flip_probability,
                   settings.min_visibility);

        return Detail::at_boundary(K_PASTE, [&]() -> Result<std::unique_ptr<CopyPasteTransform>>
        {
            return std::unique_ptr<CopyPasteTransform>(new CopyPasteTransform(settings));
        });
    }

    Result<Imaging::Labels> CopyPasteTransform::select(const Imaging::Labels& partner,
                                                       Imaging::ImageSize canvas,
                                                       Imaging::Point offset,
                                                       Imaging::Random& random)
    {
        cover_.reset(canvas, 1);
        cover_.fill(0);
        Imaging::Labels pasted;

        for (std::size_t object = 0; object < partner.size(); ++object)
        {
            if (partner.outlines()[object].empty() ||
                !random.bernoulli(settings_.object_probability))
                continue;

            Imaging::Outline outline = partner.outlines()[object];
            Imaging::map_outline(outline, 1.0f, 1.0f, offset.x, offset.y);
            SA_TRY(rasterise_one(outline, canvas, object_));
            std::uint8_t* const cover = cover_.data();
            const std::uint8_t* const drawn = object_.data();
            for (std::size_t i = 0; i < cover_.byte_count(); ++i)
                cover[i] |= drawn[i];

            Imaging::PixelBox box = partner.boxes()[object];
            box.x1 += offset.x;
            box.x2 += offset.x;
            box.y1 += offset.y;
            box.y2 += offset.y;
            pasted.add(partner.classes()[object], box, std::move(outline));
        }

        return Result<Imaging::Labels>(std::move(pasted));
    }

    Status CopyPasteTransform::drop_hidden(Imaging::Labels& labels, Imaging::ImageSize size)
    {
        std::vector<bool> is_kept(labels.size(), true);
        for (std::size_t object = 0; object < labels.size(); ++object)
        {
            std::size_t area = 0;
            std::size_t hidden = 0;
            if (!labels.outlines()[object].empty())
            {
                SA_TRY(rasterise_one(labels.outlines()[object], size, object_));
                const std::uint8_t* const drawn = object_.data();
                const std::uint8_t* const cover = cover_.data();
                for (std::size_t i = 0; i < object_.byte_count(); ++i)
                {
                    area += drawn[i];
                    hidden += drawn[i] & cover[i];
                }
            }
            else
            {
                const Imaging::PixelBox& box = labels.boxes()[object];
                const auto x1 = std::max(0, static_cast<std::int32_t>(box.x1));
                const auto y1 = std::max(0, static_cast<std::int32_t>(box.y1));
                const auto x2 = std::min(size.width, static_cast<std::int32_t>(std::ceil(box.x2)));
                const auto y2 =
                    std::min(size.height, static_cast<std::int32_t>(std::ceil(box.y2)));
                for (std::int32_t y = y1; y < y2; ++y)
                {
                    for (std::int32_t x = x1; x < x2; ++x)
                    {
                        ++area;
                        hidden += cover_.row(y)[x];
                    }
                }
            }

            if (area > 0)
                is_kept[object] = static_cast<float>(area - hidden) >=
                                  settings_.min_visibility * static_cast<float>(area);
        }

        labels.keep_if([&is_kept](std::size_t i) { return static_cast<bool>(is_kept[i]); });
        return Status();
    }

    Status CopyPasteTransform::apply(Imaging::SampleCanvas& canvas,
                                     const Imaging::PartnerContext& context,
                                     Imaging::Random& random) noexcept
    {
        const std::size_t partner = context.partners.choose(context.index, random)[0];
        const bool is_mirrored = random.bernoulli(settings_.flip_probability);
        SA_FAIL_IF(canvas.mask != nullptr && context.masks == nullptr,
                   StatusCode::InvalidDescription,
                   "{}: the sample has a mask and no source of the partners' masks", K_PASTE);

        return Detail::at_boundary(K_PASTE, [&]() -> Status
        {
            const Imaging::ImageSize size = canvas.image.size();
            SA_TRY_ASSIGN(Imaging::LoadedSample loaded,
                          Imaging::load_resized_sample(context.samples, partner, size, buffers_,
                                                       partner_, K_PASTE));
            SA_FAIL_IF(partner_.channels() != canvas.image.channels(), StatusCode::Incompatible,
                       "{}: partner {} has {} channels; the sample {}", K_PASTE, partner,
                       partner_.channels(), canvas.image.channels());

            const auto left = static_cast<std::int32_t>(random.index(
                static_cast<std::uint32_t>(size.width - partner_.width() + 1)));
            const auto top = static_cast<std::int32_t>(random.index(
                static_cast<std::uint32_t>(size.height - partner_.height() + 1)));
            Imaging::Labels source = std::move(loaded.labels);
            if (is_mirrored)
            {
                mirror(partner_);
                const auto width = static_cast<float>(partner_.width());
                Imaging::Labels flipped;
                for (std::size_t i = 0; i < source.size(); ++i)
                {
                    Imaging::Outline outline = source.outlines()[i];
                    Imaging::map_outline(outline, -1.0f, 1.0f, width, 0.0f);
                    Imaging::PixelBox box = source.boxes()[i];
                    const float x1 = width - box.x2;
                    box.x2 = width - box.x1;
                    box.x1 = x1;
                    flipped.add(source.classes()[i], box, std::move(outline));
                }
                source = std::move(flipped);
            }

            const Imaging::Point offset{static_cast<float>(left), static_cast<float>(top)};
            SA_TRY_ASSIGN(Imaging::Labels pasted, select(source, size, offset, random));
            if (pasted.is_empty())
                return Status();

            SA_TRY(drop_hidden(canvas.labels, size));
            composite(partner_, cover_, left, top, canvas.image);

            if (canvas.mask != nullptr)
            {
                SA_TRY(Imaging::load_resized_mask(*context.masks, partner, size, decoded_mask_,
                                                  partner_mask_, K_PASTE));
                SA_FAIL_IF(partner_mask_.width() != partner_.width() ||
                               partner_mask_.height() != partner_.height(),
                           StatusCode::Incompatible,
                           "{}: the mask of image {} is {}x{}; its image {}x{}", K_PASTE,
                           partner, partner_mask_.height(), partner_mask_.width(),
                           partner_.height(), partner_.width());
                if (is_mirrored)
                    mirror(partner_mask_);
                composite(partner_mask_, cover_, left, top, *canvas.mask);
            }

            for (std::size_t i = 0; i < pasted.size(); ++i)
                canvas.labels.add(pasted.classes()[i], pasted.boxes()[i], pasted.outlines()[i]);

            Imaging::clip_labels(canvas.labels, size);
            Imaging::remove_empty_boxes(canvas.labels);
            return Status();
        });
    }
    Status CopyPasteTransform::check_content(const Imaging::SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Datasets
