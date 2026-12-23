/**************************************************************************/
/* partner_mixup_transform.cpp                                            */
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
 * @file partner_mixup_transform.cpp
 * @brief Implements the Beta(k, k) draw, the letterboxed blend and the label union.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/partner_mixup_transform.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>
#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_MIXUP = "PartnerMixUpTransform";

        /** @brief Bounds the shape, so the draws fit on the stack. */
        constexpr std::int32_t K_MAX_SHAPE = 256;

        /** @brief Returns the k-th smallest of 2k - 1 uniforms, which is Beta(k, k). */
        [[nodiscard]] float draw_weight(std::int32_t k, Random& random) noexcept
        {
            std::array<float, 2 * K_MAX_SHAPE - 1> values{};
            const auto count = static_cast<std::size_t>(2 * k - 1);
            for (std::size_t i = 0; i < count; ++i)
                values[i] = random.uniform();
            std::nth_element(values.begin(), values.begin() + (k - 1), values.begin() + count);
            return values[static_cast<std::size_t>(k - 1)];
        }

        /**
         * @brief Blends @p partner, padded with @p fill and centred, into @p canvas.
         * @param own The canvas's share in 1/256.
         */
        void blend(const Image& partner, std::int32_t left, std::int32_t top, std::uint8_t fill,
                   std::int32_t own, Image& canvas) noexcept
        {
            const std::int32_t channels = canvas.channels();
            const std::int32_t other = 256 - own;
            for (std::int32_t y = 0; y < canvas.height(); ++y)
            {
                const bool is_row_inside = y >= top && y < top + partner.height();
                std::uint8_t* const out = canvas.row(y);
                for (std::int32_t x = 0; x < canvas.width(); ++x)
                {
                    const bool is_inside = is_row_inside && x >= left &&
                                           x < left + partner.width();
                    for (std::int32_t c = 0; c < channels; ++c)
                    {
                        const std::int32_t from =
                            is_inside ? partner.row(y - top)[(x - left) * channels + c] : fill;
                        std::uint8_t& value = out[x * channels + c];
                        value = static_cast<std::uint8_t>(
                            (value * own + from * other + 128) >> 8);
                    }
                }
            }
        }
    } // namespace

    Result<std::unique_ptr<PartnerMixUpTransform>> PartnerMixUpTransform::make(
        const PartnerMixUpSettings& settings) noexcept
    {
        SA_FAIL_IF(settings.shape < 1 || settings.shape > K_MAX_SHAPE,
                   StatusCode::InvalidDescription, "{}: a shape of {} is outside [1, {}]",
                   K_MIXUP, settings.shape, K_MAX_SHAPE);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<PartnerMixUpTransform>(new PartnerMixUpTransform(settings));
        });
    }

    Status PartnerMixUpTransform::check_content(const SampleContent& content) const noexcept
    {
        SA_FAIL_IF(content.masks, StatusCode::Unsupported,
                   "{}: a mask holds class indices, which do not blend", K_MIXUP);
        return Status();
    }

    Status PartnerMixUpTransform::apply(SampleCanvas& canvas, const PartnerContext& context,
                                        Random& random) noexcept
    {
        const std::size_t partner = context.partners.choose(context.index, random)[0];
        const float weight = draw_weight(settings_.shape, random);
        SA_TRY(check_content(SampleContent{false, canvas.mask != nullptr}));

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            const ImageSize size = canvas.image.size();
            SA_TRY_ASSIGN(LoadedSample loaded,
                          load_resized_sample(context.samples, partner, size, buffers_,
                                              partner_, K_MIXUP));
            SA_FAIL_IF(partner_.channels() != canvas.image.channels(), StatusCode::Incompatible,
                       "{}: partner {} has {} channels; the sample {}", K_MIXUP, partner,
                       partner_.channels(), canvas.image.channels());

            const std::int32_t left = (size.width - partner_.width()) / 2;
            const std::int32_t top = (size.height - partner_.height()) / 2;
            const auto own = static_cast<std::int32_t>(weight * 256.0f + 0.5f);
            blend(partner_, left, top, settings_.fill_value, own, canvas.image);

            for (std::size_t j = 0; j < loaded.labels.size(); ++j)
            {
                Outline outline = loaded.labels.outlines()[j];
                map_outline(outline, 1.0f, 1.0f, static_cast<float>(left),
                            static_cast<float>(top));
                PixelBox box = loaded.labels.boxes()[j];
                box.x1 += static_cast<float>(left);
                box.x2 += static_cast<float>(left);
                box.y1 += static_cast<float>(top);
                box.y2 += static_cast<float>(top);
                canvas.labels.add(loaded.labels.classes()[j], box, std::move(outline));
            }

            clip_labels(canvas.labels, size);
            remove_empty_boxes(canvas.labels);
            return Status();
        });
    }
} // namespace SushiAI::Vision::Imaging
