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
 * @brief Implements the blend of a partner image into a detection sample.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/partner_mixup_transform.hpp>

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <vector>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/letterbox.hpp>

#include "rounding.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_MIXUP = "PartnerMixUpTransform";

        /** @brief Holds the largest k of the blend weight. */
        constexpr std::int32_t K_LARGEST_SHAPE = 256;

        /** @brief Draws a Beta(k, k) value: the k-th smallest of 2k - 1 uniform draws. */
        [[nodiscard]] float draw_symmetric_beta(std::int32_t k, Random& random)
        {
            std::vector<float> draws(2 * static_cast<std::size_t>(k) - 1);
            for (float& draw : draws)
                draw = random.uniform();

            const auto median = draws.begin() + (k - 1);
            std::nth_element(draws.begin(), median, draws.end());
            return *median;
        }

        /** @brief Replaces each byte by round(weight * byte + (1 - weight) * partner byte). */
        void blend(Image& image, const Image& partner, float weight) noexcept
        {
            const double kept = weight;
            std::uint8_t* const bytes = image.data();
            const std::uint8_t* const others = partner.data();
            for (std::size_t i = 0; i < image.byte_count(); ++i)
                bytes[i] = static_cast<std::uint8_t>(
                    Detail::round_half_up(kept * bytes[i] + (1.0 - kept) * others[i]));
        }

        /** @brief Appends the objects of one set to another. */
        void append(Labels& labels, const Labels& others)
        {
            for (std::size_t i = 0; i < others.size(); ++i)
                labels.add(others.classes()[i], others.boxes()[i], others.outlines()[i]);
        }

        /** @brief Returns Unsupported for a sample that carries a mask. */
        [[nodiscard]] Status refuse_mask(bool has_mask) noexcept
        {
            SA_FAIL_IF(has_mask, StatusCode::Unsupported,
                       "{}: the sample has a mask, and class indices do not blend", K_MIXUP);

            return Status();
        }
    } // namespace

    Result<std::unique_ptr<PartnerMixUpTransform>> PartnerMixUpTransform::make(
        const PartnerMixUpSettings& settings) noexcept
    {
        SA_FAIL_IF(settings.shape < 1 || settings.shape > K_LARGEST_SHAPE,
                   StatusCode::InvalidDescription, "{}: a shape of {} must be in [1, {}]", K_MIXUP,
                   settings.shape, K_LARGEST_SHAPE);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<PartnerMixUpTransform>(new PartnerMixUpTransform(settings));
        });
    }

    Status PartnerMixUpTransform::apply(SampleCanvas& canvas, const PartnerContext& context,
                                        Random& random) noexcept
    {
        SA_TRY(refuse_mask(canvas.mask != nullptr));
        SA_FAIL_IF(canvas.image.channels() != K_RGB_CHANNELS, StatusCode::InvalidDescription,
                   "{}: an image of {} channels; a partner is loaded with {}", K_MIXUP,
                   canvas.image.channels(), K_RGB_CHANNELS);

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            const std::size_t partner = context.partners.choose(context.index, random).front();
            const float weight = draw_symmetric_beta(settings_.shape, random);

            const ImageSize size = canvas.image.size();
            SA_TRY_ASSIGN(const LoadedSample loaded,
                          load_resized_sample(context.samples, partner, size, buffers_, partner_,
                                              K_MIXUP));

            LetterboxSettings around;
            around.padding_value = settings_.fill_value;
            SA_TRY_ASSIGN(const LetterboxPlan plan,
                          plan_letterbox(around, partner_.size(), size));
            apply_letterbox(partner_.view(), plan, letterboxed_);

            blend(canvas.image, letterboxed_, weight);
            append(canvas.labels, apply_letterbox(loaded.labels, plan));
            return Status();
        });
    }

    Status PartnerMixUpTransform::check_content(const SampleContent& content) const noexcept
    {
        return refuse_mask(content.masks);
    }
} // namespace SushiAI::Vision::Imaging
