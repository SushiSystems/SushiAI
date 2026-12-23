/**************************************************************************/
/* reference_stages.cpp                                                   */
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
 * @file reference_stages.cpp
 * @brief Implements the compose rows of the reference transforms: mosaic, affine, HSV and flips.
 * @author Mustafa Garip
 */

#include "stage_families.hpp"

#include <iterator>
#include <memory>
#include <utility>

#include <SushiAI/vision/imaging/affine_transform.hpp>
#include <SushiAI/vision/imaging/flip_transform.hpp>
#include <SushiAI/vision/imaging/hsv_transform.hpp>
#include <SushiAI/vision/imaging/mosaic_transform.hpp>
#include <SushiAI/vision/imaging/vertical_flip_transform.hpp>

#include "stage_params.hpp"

namespace SushiAI::Vision::Datasets::Detail
{
    Result<Imaging::AnyTransform> make_affine_stage(const Imaging::FullAffineSettings& settings,
                                                    Imaging::ImageSize size) noexcept
    {
        const bool is_full = settings.degrees != 0.0f || settings.shear != 0.0f ||
                             settings.perspective != 0.0f;
        if (is_full)
        {
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::FullAffineTransform> full,
                          Imaging::FullAffineTransform::make(settings, size));
            return spatial_stage(std::move(full));
        }

        SA_TRY_ASSIGN(std::unique_ptr<Imaging::AffineTransform> affine,
                      Imaging::AffineTransform::make(settings.affine, size));
        return spatial_stage(std::move(affine));
    }

    namespace
    {
        [[nodiscard]] Result<Imaging::AnyTransform> make_mosaic(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::MosaicSettings settings;
            settings.probability = 1.0f;
            SA_TRY_ASSIGN(settings.fill_value, params.byte("fill_value", settings.fill_value));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::MosaicTransform> made,
                          Imaging::MosaicTransform::make(settings, request.image_size));
            return partner_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_affine(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::FullAffineSettings settings;
            SA_TRY_ASSIGN(settings.affine.scale, params.real("scale", settings.affine.scale));
            SA_TRY_ASSIGN(settings.affine.translate,
                          params.real("translate", settings.affine.translate));
            SA_TRY_ASSIGN(settings.affine.border_value,
                          params.byte("border_value", settings.affine.border_value));
            SA_TRY_ASSIGN(settings.degrees, params.real("degrees", settings.degrees));
            SA_TRY_ASSIGN(settings.shear, params.real("shear", settings.shear));
            SA_TRY_ASSIGN(settings.perspective,
                          params.real("perspective", settings.perspective));

            return make_affine_stage(settings, request.image_size);
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_hsv(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::HSVSettings settings;
            SA_TRY_ASSIGN(settings.hue_gain, params.real("hue", settings.hue_gain));
            SA_TRY_ASSIGN(settings.saturation_gain,
                          params.real("saturation", settings.saturation_gain));
            SA_TRY_ASSIGN(settings.value_gain, params.real("value", settings.value_gain));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::HSVTransform> made,
                          Imaging::HSVTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_flip(const StageRequest&)
        {
            Imaging::FlipSettings settings;
            settings.probability = 1.0f;

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::FlipTransform> made,
                          Imaging::FlipTransform::make(settings));
            return spatial_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_vertical_flip(const StageRequest&)
        {
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::VerticalFlipTransform> made,
                          Imaging::VerticalFlipTransform::make(1.0f));
            return spatial_stage(std::move(made));
        }

        constexpr std::string_view K_MOSAIC_KEYS[] = {"fill_value"};
        constexpr std::string_view K_AFFINE_KEYS[] = {
            "scale", "translate", "border_value", "degrees", "shear", "perspective"};
        constexpr std::string_view K_HSV_KEYS[] = {"hue", "saturation", "value"};
    } // namespace

    SushiRuntime::span<const TransformEntry> reference_stages() noexcept
    {
        static const TransformEntry K_ROWS[] = {
            {"mosaic", &make_mosaic, {K_MOSAIC_KEYS, std::size(K_MOSAIC_KEYS)}},
            {"affine", &make_affine, {K_AFFINE_KEYS, std::size(K_AFFINE_KEYS)}},
            {"hsv", &make_hsv, {K_HSV_KEYS, std::size(K_HSV_KEYS)}},
            {"flip", &make_flip, {}, 0.5f},
            {"vertical_flip", &make_vertical_flip, {}, 0.5f},
        };

        return {K_ROWS, std::size(K_ROWS)};
    }
} // namespace SushiAI::Vision::Datasets::Detail
