/**************************************************************************/
/* sharpness_transform.cpp                                                */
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
 * @file sharpness_transform.cpp
 * @brief Implements the random sharpness adjustment.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/sharpness_transform.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "adjustments.hpp"

namespace SushiAI::Vision::Imaging
{
    Result<std::unique_ptr<SharpnessTransform>> SharpnessTransform::make(
        const SharpnessSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.strength >= 0.0f && settings.strength <= 1.0f),
                   StatusCode::InvalidDescription, "Sharpness: a strength of {} is outside [0, 1]",
                   settings.strength);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<SharpnessTransform>(new SharpnessTransform(settings));
        });
    }

    Status SharpnessTransform::apply(Image& image, Random& random) noexcept
    {
        const float factor =
            random.uniform(1.0f - settings_.strength, 1.0f + settings_.strength);

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            Detail::sharpen(image.view(), factor, image_);
            std::swap(image, image_);
            return Status();
        });
    }
} // namespace SushiAI::Vision::Imaging
