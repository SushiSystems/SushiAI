/**************************************************************************/
/* preset_recipe.cpp                                                      */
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
 * @file preset_recipe.cpp
 * @brief Implements the reference chain.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/datasets/preset_recipe.hpp>

#include <memory>
#include <utility>

#include <SushiAI/vision/datasets/augment_pipeline.hpp>
#include <SushiAI/vision/imaging/flip_transform.hpp>
#include <SushiAI/vision/imaging/hsv_transform.hpp>
#include <SushiAI/vision/imaging/mosaic_transform.hpp>
#include <SushiAI/vision/imaging/reference_order.hpp>
#include <SushiAI/vision/imaging/vertical_flip_transform.hpp>

#include "stage_families.hpp"

namespace SushiAI::Vision::Datasets
{
    Status validate_preset(const PresetSettings& settings) noexcept
    {
        SA_FAIL_IF(settings.mosaic_epochs < 0 || settings.close_mosaic < 0,
                   StatusCode::InvalidDescription,
                   "preset: {} mosaic epochs and a close_mosaic of {}; neither is below zero",
                   settings.mosaic_epochs, settings.close_mosaic);
        SA_FAIL_IF(!(settings.vertical_flip >= 0.0f && settings.vertical_flip <= 1.0f),
                   StatusCode::InvalidDescription,
                   "preset: a vertical flip probability of {} is outside [0, 1]",
                   settings.vertical_flip);

        SA_TRY(Imaging::validate_mosaic(settings.mosaic));
        SA_TRY(Imaging::validate_full_affine(settings.affine));
        SA_TRY(Imaging::validate_hsv(settings.hsv));
        return Imaging::validate_flip(settings.flip);
    }

    std::string_view PresetRecipe::name() const noexcept
    {
        return K_PIPELINE_DEFAULT;
    }

    Result<Imaging::TransformChain> PresetRecipe::build(Imaging::ImageSize size) const noexcept
    {
        SA_TRY(validate_preset(settings_));
        Imaging::ReferenceStages stages;
        SA_TRY_ASSIGN(std::unique_ptr<Imaging::MosaicTransform> mosaic,
                      Imaging::MosaicTransform::make(settings_.mosaic, size));
        stages.mosaic = std::move(mosaic);
        stages.mosaic_gate.end_epoch = settings_.mosaic_epochs;
        stages.mosaic_gate.close_epochs = settings_.close_mosaic;

        SA_TRY_ASSIGN(stages.affine, Detail::make_affine_stage(settings_.affine, size));
        SA_TRY_ASSIGN(std::unique_ptr<Imaging::HSVTransform> hsv,
                      Imaging::HSVTransform::make(settings_.hsv));
        stages.colour = std::move(hsv);

        if (settings_.vertical_flip > 0.0f)
        {
            SA_TRY_ASSIGN(std::unique_ptr<Imaging::VerticalFlipTransform> vertical,
                          Imaging::VerticalFlipTransform::make(settings_.vertical_flip));
            stages.vertical_flip = std::move(vertical);
        }

        SA_TRY_ASSIGN(std::unique_ptr<Imaging::FlipTransform> flip,
                      Imaging::FlipTransform::make(settings_.flip));
        stages.flip = std::move(flip);

        Imaging::TransformChain chain(Imaging::StreamPolicy::Shared);
        SA_TRY(Imaging::add_reference_stages(chain, std::move(stages)));

        return Result<Imaging::TransformChain>(std::move(chain));
    }
} // namespace SushiAI::Vision::Datasets
