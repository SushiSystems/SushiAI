/**************************************************************************/
/* partner_stages.cpp                                                     */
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
 * @file partner_stages.cpp
 * @brief Implements the compose rows of the nine-tile mosaic, copy-paste and mixup.
 * @author Mustafa Garip
 */

#include "stage_families.hpp"

#include <iterator>
#include <memory>
#include <utility>

#include <SushiAI/vision/datasets/copy_paste_transform.hpp>
#include <SushiAI/vision/imaging/mosaic9_transform.hpp>
#include <SushiAI/vision/imaging/partner_mixup_transform.hpp>

#include "stage_params.hpp"

namespace SushiAI::Vision::Datasets::Detail
{
    namespace
    {
        [[nodiscard]] Result<Imaging::AnyTransform> make_mosaic9(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::MosaicSettings settings;
            settings.probability = 1.0f;
            SA_TRY_ASSIGN(settings.fill_value, params.byte("fill_value", settings.fill_value));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::Mosaic9Transform> made,
                          Imaging::Mosaic9Transform::make(settings, request.image_size));
            return partner_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_copy_paste(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            CopyPasteSettings settings;
            SA_TRY_ASSIGN(settings.object_probability,
                          params.real("object_probability", settings.object_probability));
            SA_TRY_ASSIGN(settings.min_visibility,
                          params.real("min_visibility", settings.min_visibility));
            SA_TRY_ASSIGN(settings.flip_probability,
                          params.real("flip_probability", settings.flip_probability));

            SA_TRY_ASSIGN(std::unique_ptr<CopyPasteTransform> made,
                          CopyPasteTransform::make(settings));
            return partner_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_mixup(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::PartnerMixUpSettings settings;
            SA_TRY_ASSIGN(settings.shape, params.whole("shape", settings.shape));
            SA_TRY_ASSIGN(settings.fill_value, params.byte("fill_value", settings.fill_value));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::PartnerMixUpTransform> made,
                          Imaging::PartnerMixUpTransform::make(settings));
            return partner_stage(std::move(made));
        }

        constexpr std::string_view K_MIXUP_KEYS[] = {"shape", "fill_value"};
        constexpr std::string_view K_MOSAIC9_KEYS[] = {"fill_value"};
        constexpr std::string_view K_PASTE_KEYS[] = {"object_probability", "min_visibility",
                                                     "flip_probability"};
    } // namespace

    SushiRuntime::span<const TransformEntry> partner_stages() noexcept
    {
        static const TransformEntry K_ROWS[] = {
            {"mosaic9", &make_mosaic9, {K_MOSAIC9_KEYS, std::size(K_MOSAIC9_KEYS)}},
            {"copy_paste", &make_copy_paste, {K_PASTE_KEYS, std::size(K_PASTE_KEYS)}},
            {"mixup", &make_mixup, {K_MIXUP_KEYS, std::size(K_MIXUP_KEYS)}, 0.15f},
        };

        return {K_ROWS, std::size(K_ROWS)};
    }
} // namespace SushiAI::Vision::Datasets::Detail
