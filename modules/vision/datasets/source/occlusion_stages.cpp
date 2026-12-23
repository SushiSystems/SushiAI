/**************************************************************************/
/* occlusion_stages.cpp                                                   */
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
 * @file occlusion_stages.cpp
 * @brief Implements the compose rows of random erasing, coarse dropout and GridMask.
 * @author Mustafa Garip
 */

#include "stage_families.hpp"

#include <iterator>
#include <memory>
#include <string>
#include <utility>

#include <SushiAI/vision/imaging/coarse_dropout_transform.hpp>
#include <SushiAI/vision/imaging/grid_mask_transform.hpp>
#include <SushiAI/vision/imaging/random_erasing_transform.hpp>

#include "stage_params.hpp"

namespace SushiAI::Vision::Datasets::Detail
{
    namespace
    {
        /** @brief Returns the fill @p word names. */
        [[nodiscard]] Result<Imaging::EraseFill> fill_of(const std::string& word,
                                                         std::string_view context)
        {
            SA_FAIL_IF(word != "constant" && word != "mean" && word != "noise",
                       StatusCode::InvalidDescription,
                       "{}: fill is '{}'; it is 'constant', 'mean' or 'noise'", context, word);
            if (word == "mean")
                return Imaging::EraseFill::Mean;
            if (word == "noise")
                return Imaging::EraseFill::Noise;
            return Imaging::EraseFill::Constant;
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_random_erasing(
            const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::RandomErasingSettings settings;
            SA_TRY_ASSIGN(settings.area_min, params.real("area_min", settings.area_min));
            SA_TRY_ASSIGN(settings.area_max, params.real("area_max", settings.area_max));
            SA_TRY_ASSIGN(settings.ratio_min, params.real("ratio_min", settings.ratio_min));
            SA_TRY_ASSIGN(settings.ratio_max, params.real("ratio_max", settings.ratio_max));
            SA_TRY_ASSIGN(const std::string word, params.word("fill", "constant"));
            SA_TRY_ASSIGN(settings.fill, fill_of(word, request.context));
            SA_TRY_ASSIGN(settings.value, params.byte("value", settings.value));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::RandomErasingTransform> made,
                          Imaging::RandomErasingTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_coarse_dropout(
            const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::CoarseDropoutSettings settings;
            SA_TRY_ASSIGN(settings.holes_max, params.whole("holes_max", settings.holes_max));
            SA_TRY_ASSIGN(settings.side_min, params.real("side_min", settings.side_min));
            SA_TRY_ASSIGN(settings.side_max, params.real("side_max", settings.side_max));
            SA_TRY_ASSIGN(settings.value, params.byte("value", settings.value));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::CoarseDropoutTransform> made,
                          Imaging::CoarseDropoutTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        [[nodiscard]] Result<Imaging::AnyTransform> make_grid_mask(const StageRequest& request)
        {
            const StageParams params(request.section, request.context);
            Imaging::GridMaskSettings settings;
            SA_TRY_ASSIGN(settings.period_min, params.real("period_min", settings.period_min));
            SA_TRY_ASSIGN(settings.period_max, params.real("period_max", settings.period_max));
            SA_TRY_ASSIGN(settings.ratio, params.real("ratio", settings.ratio));
            SA_TRY_ASSIGN(settings.value, params.byte("value", settings.value));

            SA_TRY_ASSIGN(std::unique_ptr<Imaging::GridMaskTransform> made,
                          Imaging::GridMaskTransform::make(settings));
            return pixel_stage(std::move(made));
        }

        constexpr std::string_view K_ERASE_KEYS[] = {"area_min", "area_max", "ratio_min",
                                                     "ratio_max", "fill", "value"};
        constexpr std::string_view K_DROPOUT_KEYS[] = {"holes_max", "side_min", "side_max",
                                                       "value"};
        constexpr std::string_view K_GRID_KEYS[] = {"period_min", "period_max", "ratio",
                                                    "value"};
    } // namespace

    SushiRuntime::span<const TransformEntry> occlusion_stages() noexcept
    {
        static const TransformEntry K_ROWS[] = {
            {"random_erasing", &make_random_erasing, {K_ERASE_KEYS, std::size(K_ERASE_KEYS)}},
            {"coarse_dropout", &make_coarse_dropout,
             {K_DROPOUT_KEYS, std::size(K_DROPOUT_KEYS)}},
            {"grid_mask", &make_grid_mask, {K_GRID_KEYS, std::size(K_GRID_KEYS)}},
        };

        return {K_ROWS, std::size(K_ROWS)};
    }
} // namespace SushiAI::Vision::Datasets::Detail
