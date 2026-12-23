/**************************************************************************/
/* mosaic_transform.cpp                                                   */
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
 * @file mosaic_transform.cpp
 * @brief Implements the mosaic stage: partner loads, composition and the aligned mask.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/mosaic_transform.hpp>

#include <string_view>
#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_MOSAIC = "MosaicTransform";
    } // namespace

    Result<std::unique_ptr<MosaicTransform>> MosaicTransform::make(const MosaicSettings& settings,
                                                                   ImageSize size) noexcept
    {
        SA_TRY(validate_mosaic(settings));
        SA_TRY(validate_mosaic_size(size));

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<MosaicTransform>(new MosaicTransform(settings, size));
        });
    }

    Status MosaicTransform::apply(SampleCanvas& canvas, const PartnerContext& context,
                                  Random& random) noexcept
    {
        SA_TRY_ASSIGN(const MosaicDraw draw,
                      draw_mosaic(settings_, size_, context.index, context.partners, random));
        if (!draw.is_enabled)
            return Status();

        SA_FAIL_IF(canvas.mask != nullptr && context.masks == nullptr,
                   StatusCode::InvalidDescription,
                   "{}: the sample has a mask and no source of the partners' masks", K_MOSAIC);

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate,
                                      [&]() { return compose(canvas, context, draw); });
    }

    Status MosaicTransform::compose(SampleCanvas& canvas, const PartnerContext& context,
                                    const MosaicDraw& draw)
    {
        std::array<Labels, K_MOSAIC_PATCHES> labels;
        std::array<ImageView, K_MOSAIC_PATCHES> views;
        std::array<ImageSize, K_MOSAIC_PATCHES> sizes;
        labels[0] = std::move(canvas.labels);
        views[0] = canvas.image.view();
        sizes[0] = canvas.image.size();

        for (std::size_t i = 0; i < K_MOSAIC_PARTNERS; ++i)
        {
            SA_TRY_ASSIGN(LoadedSample partner,
                          load_resized_sample(context.samples, draw.partners[i], size_, buffers_,
                                              partners_[i], K_MOSAIC));
            labels[i + 1] = std::move(partner.labels);
            views[i + 1] = partners_[i].view();
            sizes[i + 1] = partners_[i].size();
        }

        SA_TRY_ASSIGN(MosaicPlan plan, plan_mosaic(settings_, draw, size_, sizes));
        SA_TRY(apply_mosaic(views, plan, image_));
        canvas.labels = apply_mosaic(labels, plan);

        if (canvas.mask != nullptr)
        {
            std::array<ImageView, K_MOSAIC_PATCHES> mask_views;
            mask_views[0] = canvas.mask->view();

            for (std::size_t i = 0; i < K_MOSAIC_PARTNERS; ++i)
            {
                SA_TRY(load_resized_mask(*context.masks, draw.partners[i], size_, decoded_mask_,
                                         partner_masks_[i], K_MOSAIC));
                SA_FAIL_IF(partner_masks_[i].size() != sizes[i + 1], StatusCode::Incompatible,
                           "{}: the mask of image {} is loaded at {}x{}; its image at {}x{}",
                           K_MOSAIC, draw.partners[i], partner_masks_[i].height(),
                           partner_masks_[i].width(), sizes[i + 1].height, sizes[i + 1].width);
                mask_views[i + 1] = partner_masks_[i].view();
            }

            plan.fill_value = canvas.mask_void_value;
            SA_TRY(apply_mosaic(mask_views, plan, mask_));
            std::swap(*canvas.mask, mask_);
        }

        std::swap(canvas.image, image_);
        return Status();
    }
    Status MosaicTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
