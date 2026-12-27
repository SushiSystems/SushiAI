/**************************************************************************/
/* full_affine_transform.hpp                                              */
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
 * @file full_affine_transform.hpp
 * @brief Declares rotation, scale, shear, translation and perspective as one spatial transform.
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
    /** @brief Holds the half-ranges of one random projective warp. */
    struct FullAffineSettings
    {
        /** @brief Holds scale, translate, the border byte and the candidate filters. */
        AffineSettings affine{};

        /** @brief Holds the rotation half-range in degrees, in [0, 180]. */
        float degrees = 0.0f;

        /** @brief Holds the shear half-range in degrees, in [0, 80]. */
        float shear = 0.0f;

        /** @brief Holds the perspective half-range, in [0, 0.01]. */
        float perspective = 0.0f;
    };

    /** @brief Returns InvalidDescription for a setting outside its range. */
    [[nodiscard]] Status validate_full_affine(const FullAffineSettings& settings) noexcept;

    /**
     * @brief Warps a sample by M = T(tx, ty) S(s) R(a) H(b) P(px, py) C into the output size.
     *
     * C centres the source, P has the last row (px, py, 1), H is x + tan(b) y, R turns, S scales
     * and T moves. Draws: s, tx, ty as plan_affine, then a, b, px, py, each within its half-range.
     * A pixel behind the view takes the border and an object with a point behind it is dropped.
     * Pixels are bilinear and the mask nearest; labels clip and filter as in apply_affine.
     */
    class FullAffineTransform final : public SpatialTransform
    {
        public:
            /**
             * @brief Builds the warp into @p output.
             * @return The transform; InvalidDescription for what validate_full_affine refuses
             *         or a size outside the bounds of an image.
             */
            [[nodiscard]] static Result<std::unique_ptr<FullAffineTransform>> make(
                const FullAffineSettings& settings, ImageSize output) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            /** @brief Takes boxes and masks, which it moves with the image. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings and a size that make() has checked. */
            FullAffineTransform(const FullAffineSettings& settings, ImageSize output) noexcept
                : settings_(settings), output_(output)
            {

            }

            /// @brief Holds the settings.
            FullAffineSettings settings_;

            /// @brief Holds the output size.
            ImageSize output_;

            /// @brief Holds the warped image before it replaces the canvas image.
            Image image_;

            /// @brief Holds the warped mask before it replaces the canvas mask.
            Image mask_;
    };
} // namespace SushiAI::Vision::Imaging
