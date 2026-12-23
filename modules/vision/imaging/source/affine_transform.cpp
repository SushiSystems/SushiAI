/**************************************************************************/
/* affine_transform.cpp                                                   */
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
 * @file affine_transform.cpp
 * @brief Implements the affine stage over the plan, the warp and the nearest mask warp.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/affine_transform.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/affine_nearest.hpp>

namespace SushiAI::Vision::Imaging
{
    Result<std::unique_ptr<AffineTransform>> AffineTransform::make(const AffineSettings& settings,
                                                                   ImageSize output) noexcept
    {
        SA_TRY(validate_affine(settings));
        SA_FAIL_IF(!is_valid_size(output), StatusCode::InvalidDescription,
                   "AffineTransform: an output size of {}x{} is outside [1, {}]", output.height,
                   output.width, K_MAX_IMAGE_SIDE);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<AffineTransform>(new AffineTransform(settings, output));
        });
    }

    Status AffineTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        SA_TRY_ASSIGN(const AffinePlan plan, plan_affine(settings_, canvas.image.size(), output_, random));

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
        {
            apply_affine(canvas.image.view(), plan, image_);
            canvas.labels = apply_affine(canvas.labels, plan);
            std::swap(canvas.image, image_);

            if (canvas.mask == nullptr)
                return Status();

            AffinePlan warp = plan;
            warp.border_value = canvas.mask_void_value;
            SA_TRY(apply_affine_nearest(canvas.mask->view(), warp, mask_));
            std::swap(*canvas.mask, mask_);
            return Status();
        });
    }
    Status AffineTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
