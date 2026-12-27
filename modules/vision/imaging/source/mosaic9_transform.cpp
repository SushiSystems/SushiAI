/**************************************************************************/
/* mosaic9_transform.cpp                                                  */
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
 * @file mosaic9_transform.cpp
 * @brief Implements the placement of nine tiles and the crop of the grid.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/mosaic9_transform.hpp>

#include <cstring>
#include <string_view>
#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>

#include "crop.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_MOSAIC9 = "Mosaic9Transform";

        /** @brief Holds the grid cell of each tile: the sample first, then the others. */
        constexpr std::array<std::pair<std::int32_t, std::int32_t>, K_MOSAIC9_TILES> K_CELLS = {{
            {1, 1}, {0, 0}, {1, 0}, {2, 0}, {0, 1}, {2, 1}, {0, 2}, {1, 2}, {2, 2},
        }};

        /** @brief Returns where a tile of @p extent starts in cell @p cell of @p side. */
        [[nodiscard]] std::int32_t tile_start(std::int32_t cell, std::int32_t side,
                                              std::int32_t extent) noexcept
        {
            if (cell == 0)
                return side - extent;
            if (cell == 1)
                return side + (side - extent) / 2;
            return 2 * side;
        }

        /** @brief Copies an image into a grid with its top-left corner at (left, top). */
        void blit(ImageView source, std::int32_t left, std::int32_t top, Image& grid) noexcept
        {
            const auto bytes = static_cast<std::size_t>(source.width()) * source.channels();
            for (std::int32_t y = 0; y < source.height(); ++y)
                std::memcpy(grid.row(top + y) + left * source.channels(), source.row(y), bytes);
        }
    } // namespace

    Result<std::unique_ptr<Mosaic9Transform>> Mosaic9Transform::make(
        const MosaicSettings& settings, ImageSize size) noexcept
    {
        SA_TRY(validate_mosaic(settings));
        SA_TRY(validate_mosaic_size(size));
        SA_FAIL_IF(3 * size.height > K_MAX_IMAGE_SIDE || 3 * size.width > K_MAX_IMAGE_SIDE,
                   StatusCode::InvalidDescription,
                   "{}: a size of {}x{} makes a grid larger than {} a side", K_MOSAIC9,
                   size.height, size.width, K_MAX_IMAGE_SIDE);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<Mosaic9Transform>(new Mosaic9Transform(settings, size));
        });
    }

    Status Mosaic9Transform::apply(SampleCanvas& canvas, const PartnerContext& context,
                                   Random& random) noexcept
    {
        // Three calls give nine choices, of which eight are used; the gate is drawn after them.
        std::array<std::size_t, K_MOSAIC9_TILES - 1> partners{};
        std::size_t filled = 0;
        while (filled < partners.size())
        {
            for (std::size_t partner : context.partners.choose(context.index, random))
            {
                if (filled < partners.size())
                    partners[filled++] = partner;
            }
        }

        if (!random.bernoulli(settings_.probability))
            return Status();

        SA_FAIL_IF(canvas.mask != nullptr && context.masks == nullptr,
                   StatusCode::InvalidDescription,
                   "{}: the sample has a mask and no source of the partners' masks", K_MOSAIC9);

        const auto left = static_cast<std::int32_t>(
            random.index(static_cast<std::uint32_t>(size_.width + 1)));
        const auto top = static_cast<std::int32_t>(
            random.index(static_cast<std::uint32_t>(size_.height + 1)));

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return compose(canvas, context, partners, left, top);
        });
    }

    Status Mosaic9Transform::compose(
        SampleCanvas& canvas, const PartnerContext& context,
        const std::array<std::size_t, K_MOSAIC9_TILES - 1>& partners, std::int32_t left,
        std::int32_t top)
    {
        const std::int32_t channels = canvas.image.channels();
        const ImageSize grid{3 * size_.height, 3 * size_.width};
        grid_.reset(grid, channels);
        grid_.fill(settings_.fill_value);
        if (canvas.mask != nullptr)
        {
            grid_mask_.reset(grid, 1);
            grid_mask_.fill(canvas.mask_void_value);
        }

        Labels joined;
        for (std::size_t tile = 0; tile < K_MOSAIC9_TILES; ++tile)
        {
            ImageView view = canvas.image.view();
            Labels labels;
            if (tile == 0)
            {
                labels = std::move(canvas.labels);
            }
            else
            {
                SA_TRY_ASSIGN(LoadedSample partner,
                              load_resized_sample(context.samples, partners[tile - 1], size_,
                                                  buffers_, partners_[tile - 1], K_MOSAIC9));
                labels = std::move(partner.labels);
                view = partners_[tile - 1].view();
            }

            SA_FAIL_IF(view.channels() != channels || view.height() > size_.height ||
                           view.width() > size_.width,
                       StatusCode::Incompatible,
                       "{}: tile {} is {}x{}x{}; it must fit {}x{} with {} channels", K_MOSAIC9,
                       tile, view.height(), view.width(), view.channels(), size_.height,
                       size_.width, channels);

            const std::int32_t x = tile_start(K_CELLS[tile].first, size_.width, view.width());
            const std::int32_t y = tile_start(K_CELLS[tile].second, size_.height, view.height());
            blit(view, x, y, grid_);

            if (canvas.mask != nullptr)
            {
                ImageView mask = canvas.mask->view();
                if (tile > 0)
                {
                    SA_TRY(load_resized_mask(*context.masks, partners[tile - 1], size_,
                                             decoded_mask_, partner_masks_[tile - 1],
                                             K_MOSAIC9));
                    mask = partner_masks_[tile - 1].view();
                }
                SA_FAIL_IF(mask.size() != view.size(), StatusCode::Incompatible,
                           "{}: the mask of tile {} is {}x{}; its image {}x{}", K_MOSAIC9, tile,
                           mask.height(), mask.width(), view.height(), view.width());
                blit(mask, x, y, grid_mask_);
            }

            for (std::size_t j = 0; j < labels.size(); ++j)
            {
                Outline outline = labels.outlines()[j];
                map_outline(outline, 1.0f, 1.0f, static_cast<float>(x), static_cast<float>(y));
                PixelBox box = labels.boxes()[j];
                box.x1 += static_cast<float>(x);
                box.x2 += static_cast<float>(x);
                box.y1 += static_cast<float>(y);
                box.y2 += static_cast<float>(y);
                joined.add(labels.classes()[j], box, std::move(outline));
            }
        }

        std::swap(canvas.image, grid_);
        canvas.labels = std::move(joined);
        if (canvas.mask != nullptr)
            std::swap(*canvas.mask, grid_mask_);

        const Detail::PixelRect window{left, top, 2 * size_.width, 2 * size_.height};
        Detail::crop_canvas(canvas, window, grid_, grid_mask_);
        return Status();
    }
    Status Mosaic9Transform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
