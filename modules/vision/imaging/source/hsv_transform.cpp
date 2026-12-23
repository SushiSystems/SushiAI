/**************************************************************************/
/* hsv_transform.cpp                                                      */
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
 * @file hsv_transform.cpp
 * @brief Implements the hue, saturation and value stage.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/hsv_transform.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Imaging
{
    Result<std::unique_ptr<HSVTransform>> HSVTransform::make(const HSVSettings& settings) noexcept
    {
        SA_TRY(validate_hsv(settings));

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<HSVTransform>(new HSVTransform(settings));
        });
    }

    Status HSVTransform::apply(Image& image, Random& random) noexcept
    {
        SA_FAIL_IF(image.channels() != K_RGB_CHANNELS, StatusCode::Incompatible,
                   "HSVTransform: the image has {} channels; it jitters {}", image.channels(),
                   K_RGB_CHANNELS);
        SA_TRY_ASSIGN(const HSVPlan plan, plan_hsv(settings_, random));

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            apply_hsv(image.view(), plan, image_);
            std::swap(image, image_);
            return Status();
        });
    }
} // namespace SushiAI::Vision::Imaging
