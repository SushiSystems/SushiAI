/**************************************************************************/
/* flip_transform.cpp                                                     */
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
 * @file flip_transform.cpp
 * @brief Implements the horizontal flip stage.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/flip_transform.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Imaging
{
    Result<std::unique_ptr<FlipTransform>> FlipTransform::make(const FlipSettings& settings) noexcept
    {
        SA_TRY(validate_flip(settings));

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<FlipTransform>(new FlipTransform(settings));
        });
    }

    Status FlipTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        SA_TRY_ASSIGN(const FlipPlan plan, plan_flip(settings_, canvas.image.size(), random));

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            apply_flip(canvas.image.view(), plan, image_);
            canvas.labels = apply_flip(canvas.labels, plan);
            std::swap(canvas.image, image_);

            if (canvas.mask != nullptr)
            {
                apply_flip(canvas.mask->view(), plan, mask_);
                std::swap(*canvas.mask, mask_);
            }

            return Status();
        });
    }
    Status FlipTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
