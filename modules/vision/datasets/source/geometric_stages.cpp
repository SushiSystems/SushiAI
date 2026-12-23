/**************************************************************************/
/* geometric_stages.cpp                                                   */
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
 * @file geometric_stages.cpp
 * @brief Implements the compose rows of the crops, turns, deformation and aspect pad.
 * @author Mustafa Garip
 */

#include "stage_families.hpp"

#include <iterator>
#include <memory>
#include <string>
#include <utility>

#include <SushiAI/vision/imaging/aspect_pad_transform.hpp>
#include <SushiAI/vision/imaging/elastic_transform.hpp>
#include <SushiAI/vision/imaging/min_iou_crop_transform.hpp>
#include <SushiAI/vision/imaging/object_centric_crop_transform.hpp>
#include <SushiAI/vision/imaging/random_resized_crop_transform.hpp>
#include <SushiAI/vision/imaging/rot90_transform.hpp>

#include "stage_params.hpp"

namespace SushiAI::Vision::Datasets::Detail
{
    namespace
    {
        /** @brief Holds a spelled interpolation and its value. */
        struct InterpolationName
        {
            std::string_view name;        /**< As a data section spells it. */
            Imaging::Interpolation value; /**< The kernel. */
        };

        /** @brief Holds every interpolation a crop accepts. */
        constexpr InterpolationName K_INTERPOLATIONS[] = {
            {"bilinear", Imaging::Interpolation::Bilinear},
            {"bicubic", Imaging::Interpolation::Bicubic},
            {"area", Imaging::Interpolation::Area},
            {"random", Imaging::Interpolation::Random},
        };

        /** @brief Returns the interpolation @p word names. */
        [[nodiscard]] Result<Imaging::Interpolation> interpolation_of(const std::string& word,
                                                                      std::string_view context)
        {
            const InterpolationName* found = nullptr;
            for (const InterpolationName& row : K_INTERPOLATIONS)
            {
                if (row.name == word)
                    found = &row;
            }

            SA_FAIL_IF(found == nullptr, StatusCode::InvalidDescription,
                       "{}: interpolation is '{}'; it is 'bilinear', 'bicubic', 'area' or "
                       "'random'",
                       context, word);
            return found->value;
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_random_resized_crop(
            const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::RandomResizedCropSettings settings;
            SA_TRY_ASSIGN(settings.scale_min, params.real("scale_min", settings.scale_min));
            SA_TRY_ASSIGN(settings.scale_max, params.real("scale_max", settings.scale_max));
            SA_TRY_ASSIGN(settings.ratio_min, params.real("ratio_min", settings.ratio_min));
            SA_TRY_ASSIGN(settings.ratio_max, params.real("ratio_max", settings.ratio_max));
            SA_TRY_ASSIGN(const std::string word, params.word("interpolation", "bilinear"));
            SA_TRY_ASSIGN(settings.interpolation, interpolation_of(word, request.context));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::RandomResizedCropTransform> made,
                          Imaging::RandomResizedCropTransform::make(settings, request.image_size));
            return spatial_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_min_iou_crop(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::MinIoUCropSettings settings;
            SA_TRY_ASSIGN(settings.min_side, params.real("min_side", settings.min_side));
            SA_TRY_ASSIGN(settings.max_aspect, params.real("max_aspect", settings.max_aspect));
            SA_TRY_ASSIGN(settings.attempts, params.whole("attempts", settings.attempts));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::MinIoUCropTransform> made,
                          Imaging::MinIoUCropTransform::make(settings));
            return spatial_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_object_centric_crop(
            const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::ObjectCentricCropSettings settings;
            SA_TRY_ASSIGN(settings.scale_min, params.real("scale_min", settings.scale_min));
            SA_TRY_ASSIGN(settings.scale_max, params.real("scale_max", settings.scale_max));
            SA_TRY_ASSIGN(settings.jitter, params.real("jitter", settings.jitter));
            SA_TRY_ASSIGN(settings.favour_rare,
                          params.flag("favour_rare", settings.favour_rare));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::ObjectCentricCropTransform> made,
                          Imaging::ObjectCentricCropTransform::make(settings));
            return spatial_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_rot90(const StageRequest&)
        {
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::Rot90Transform> made,
                          Imaging::Rot90Transform::make());
            return spatial_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_elastic(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::ElasticSettings settings;
            SA_TRY_ASSIGN(settings.alpha, params.real("alpha", settings.alpha));
            SA_TRY_ASSIGN(settings.sigma, params.real("sigma", settings.sigma));
            SA_TRY_ASSIGN(settings.border_value,
                          params.byte("border_value", settings.border_value));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::ElasticTransform> made,
                          Imaging::ElasticTransform::make(settings));
            return spatial_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_aspect_pad(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::AspectPadSettings settings;
            SA_TRY_ASSIGN(settings.random_position,
                          params.flag("random_position", settings.random_position));
            SA_TRY_ASSIGN(settings.scale_up, params.flag("scale_up", settings.scale_up));
            SA_TRY_ASSIGN(settings.replicate, params.flag("replicate", settings.replicate));
            SA_TRY_ASSIGN(settings.fill_value, params.byte("fill_value", settings.fill_value));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::AspectPadTransform> made,
                          Imaging::AspectPadTransform::make(settings, request.image_size));
            return spatial_stage(std::move(made));
        }

        constexpr std::string_view K_CROP_KEYS[] = {"scale_min", "scale_max", "ratio_min",
                                                    "ratio_max", "interpolation"};
        constexpr std::string_view K_MIN_IOU_KEYS[] = {"min_side", "max_aspect", "attempts"};
        constexpr std::string_view K_OBJECT_KEYS[] = {"scale_min", "scale_max", "jitter",
                                                      "favour_rare"};
        constexpr std::string_view K_ELASTIC_KEYS[] = {"alpha", "sigma", "border_value"};
        constexpr std::string_view K_PAD_KEYS[] = {"random_position", "scale_up", "replicate",
                                                   "fill_value"};
    } // namespace

    SushiRuntime::span<const TransformEntry> geometric_stages() noexcept
    {
        static const TransformEntry K_ROWS[] = {
            {"random_resized_crop", &make_random_resized_crop,
             {K_CROP_KEYS, std::size(K_CROP_KEYS)}},
            {"min_iou_crop", &make_min_iou_crop, {K_MIN_IOU_KEYS, std::size(K_MIN_IOU_KEYS)}},
            {"object_centric_crop", &make_object_centric_crop,
             {K_OBJECT_KEYS, std::size(K_OBJECT_KEYS)}},
            {"rot90", &make_rot90, {}},
            {"elastic", &make_elastic, {K_ELASTIC_KEYS, std::size(K_ELASTIC_KEYS)}},
            {"aspect_pad", &make_aspect_pad, {K_PAD_KEYS, std::size(K_PAD_KEYS)}},
        };

        return {K_ROWS, std::size(K_ROWS)};
    }
} // namespace SushiAI::Vision::Datasets::Detail
