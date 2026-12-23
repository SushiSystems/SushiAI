/**************************************************************************/
/* affine_transform.hpp                                                   */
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
 * @file affine_transform.hpp
 * @brief Declares the random scale and translation as a spatial transform of a chain.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/affine.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/spatial_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Warps a sample by plan_affine into the output size, mask with nearest sampling. */
    class AffineTransform final : public SpatialTransform
    {
        public:
            /**
             * @brief Builds the warp into @p output.
             * @return The transform; InvalidDescription for settings validate_affine refuses or
             *         a size outside the bounds of an image.
             */
            [[nodiscard]] static Result<std::unique_ptr<AffineTransform>> make(
                const AffineSettings& settings, ImageSize output) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            /** @brief Takes boxes and masks, which it moves with the image. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings and a size that make() has checked. */
            AffineTransform(const AffineSettings& settings, ImageSize output) noexcept
                : settings_(settings), output_(output)
            {

            }

            /// @brief Holds the settings.
            AffineSettings settings_;

            /// @brief Holds the output size.
            ImageSize output_;

            /// @brief Holds the warped image before it replaces the canvas image.
            Image image_;

            /// @brief Holds the warped mask before it replaces the canvas mask.
            Image mask_;
    };
} // namespace SushiAI::Vision::Imaging
