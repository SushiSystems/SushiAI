/**************************************************************************/
/* one_of_pixel_transform.cpp                                             */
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
 * @file one_of_pixel_transform.cpp
 * @brief Implements the draw of one pixel transform.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/one_of_pixel_transform.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Imaging
{
    Result<std::unique_ptr<OneOfPixelTransform>> OneOfPixelTransform::make(
        std::vector<std::unique_ptr<PixelTransform>> choices) noexcept
    {
        SA_FAIL_IF(choices.empty(), StatusCode::InvalidDescription,
                   "OneOfPixelTransform: there is nothing to draw from");
        for (const std::unique_ptr<PixelTransform>& choice : choices)
        {
            SA_FAIL_IF(choice == nullptr, StatusCode::InvalidDescription,
                       "OneOfPixelTransform: a choice is null");
        }

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<OneOfPixelTransform>(
                new OneOfPixelTransform(std::move(choices)));
        });
    }

    Status OneOfPixelTransform::apply(Image& image, Random& random) noexcept
    {
        const std::uint32_t chosen =
            random.index(static_cast<std::uint32_t>(choices_.size()));
        return choices_[chosen]->apply(image, random);
    }
} // namespace SushiAI::Vision::Imaging
