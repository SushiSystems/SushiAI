/**************************************************************************/
/* policy_stages.cpp                                                      */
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
 * @file policy_stages.cpp
 * @brief Implements the compose rows of the augmentation policies.
 * @author Mustafa Garip
 */

#include "stage_families.hpp"

#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/augmix_transform.hpp>
#include <SushiAI/vision/imaging/gaussian_blur_transform.hpp>
#include <SushiAI/vision/imaging/grayscale_transform.hpp>
#include <SushiAI/vision/imaging/magnitude_policy_transform.hpp>
#include <SushiAI/vision/imaging/one_of_pixel_transform.hpp>
#include <SushiAI/vision/imaging/tone_transform.hpp>

#include "stage_params.hpp"

namespace SushiAI::Vision::Datasets::Detail
{
    namespace
    {
        /** @brief Builds 3-Augment: one of grayscale, solarize and Gaussian blur. */
        [[nodiscard]] Result<Imaging::AnyTransform> make_three_augment(const StageRequest&)
        {
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::GrayscaleTransform> gray,
                          Imaging::GrayscaleTransform::make());
            Imaging::ToneSettings solarize;
            solarize.operation = Imaging::ToneOperation::Solarize;
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::ToneTransform> invert,
                          Imaging::ToneTransform::make(solarize));
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::GaussianBlurTransform> blur,
                          Imaging::GaussianBlurTransform::make({}));

            std::vector<std::unique_ptr<Imaging::PixelTransform>> choices;
            SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                choices.push_back(std::move(gray));
                choices.push_back(std::move(invert));
                choices.push_back(std::move(blur));
                return Status();
            }));
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::OneOfPixelTransform> made,
                          Imaging::OneOfPixelTransform::make(std::move(choices)));
            return pixel_stage(std::move(made));
        }

        /** @brief Builds a magnitude policy, reading what it lets a section state. */
        [[nodiscard]] Result<Imaging::AnyTransform> make_policy(
            const StageRequest& request, Imaging::MagnitudePolicySettings settings)
        {
            const StageParams params(request.section, request.context);
            SA_TRY_ASSIGN(settings.operations, params.whole("ops", settings.operations));
            SA_TRY_ASSIGN(settings.magnitude, params.whole("magnitude", settings.magnitude));
            SA_TRY_ASSIGN(settings.fill_value, params.byte("fill_value", settings.fill_value));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::MagnitudePolicyTransform> made,
                          Imaging::MagnitudePolicyTransform::make(settings));
            return spatial_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_rand_augment(const StageRequest& request)
        {
            return make_policy(request, Imaging::MagnitudePolicySettings{});
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_trivial_augment(
            const StageRequest& request)
        {
            Imaging::MagnitudePolicySettings settings;
            settings.operations = 1;
            settings.magnitude = -1;
            settings.ranges = Imaging::PolicyRanges::Wide;
            return make_policy(request, settings);
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_augmix(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::AugMixSettings settings;
            SA_TRY_ASSIGN(settings.width, params.whole("width", settings.width));
            SA_TRY_ASSIGN(settings.severity, params.whole("severity", settings.severity));
            SA_TRY_ASSIGN(settings.keep_first_copy,
                          params.flag("keep_first_copy", settings.keep_first_copy));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::AugMixTransform> made,
                          Imaging::AugMixTransform::make(settings));
            return spatial_stage(std::move(made));
        }

        constexpr std::string_view K_RAND_KEYS[] = {"ops", "magnitude", "fill_value"};
        constexpr std::string_view K_TRIVIAL_KEYS[] = {"fill_value"};
        constexpr std::string_view K_AUGMIX_KEYS[] = {"width", "severity", "keep_first_copy"};
    } // namespace

    SushiRuntime::span<const TransformEntry> policy_stages() noexcept
    {
        static const TransformEntry K_ROWS[] = {
            {"three_augment", &make_three_augment, {}},
            {"rand_augment", &make_rand_augment, {K_RAND_KEYS, std::size(K_RAND_KEYS)}},
            {"trivial_augment", &make_trivial_augment,
             {K_TRIVIAL_KEYS, std::size(K_TRIVIAL_KEYS)}},
            {"augmix", &make_augmix, {K_AUGMIX_KEYS, std::size(K_AUGMIX_KEYS)}},
        };

        return {K_ROWS, std::size(K_ROWS)};
    }
} // namespace SushiAI::Vision::Datasets::Detail
