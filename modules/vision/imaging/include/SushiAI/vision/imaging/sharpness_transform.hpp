/**************************************************************************/
/* sharpness_transform.hpp                                                */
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
 * @file sharpness_transform.hpp
 * @brief Declares PIL's sharpness adjustment with a random factor.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/pixel_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds the half-range of the factor around 1. */
    struct SharpnessSettings
    {
        float strength = 0.9f; /**< Factor drawn in [1 - s, 1 + s], s in [0, 1]. */
    };

    /** @brief Blends an image with its smoothing: below 1 blurs, above 1 sharpens. */
    class SharpnessTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the adjustment.
             * @return The transform; InvalidDescription for a strength outside [0, 1].
             */
            [[nodiscard]] static Result<std::unique_ptr<SharpnessTransform>> make(
                const SharpnessSettings& settings) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit SharpnessTransform(const SharpnessSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            SharpnessSettings settings_;

            /// @brief Holds the adjusted image before the swap.
            Image image_;
    };
} // namespace SushiAI::Vision::Imaging
