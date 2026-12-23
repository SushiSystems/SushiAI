/**************************************************************************/
/* color_jitter_transform.hpp                                             */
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
 * @file color_jitter_transform.hpp
 * @brief Declares the brightness, contrast, saturation and hue jitter in random order.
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
    /** @brief Holds the half-ranges of the four adjustments; 0 leaves one out. */
    struct ColorJitterSettings
    {
        float brightness = 0.4f; /**< Factor drawn in [1 - b, 1 + b], b in [0, 1]. */
        float contrast = 0.4f;   /**< Factor drawn in [1 - c, 1 + c], c in [0, 1]. */
        float saturation = 0.4f; /**< Factor drawn in [1 - s, 1 + s], s in [0, 1]. */
        float hue = 0.0f;        /**< Turns drawn in [-h, h], h in [0, 0.5]. */
    };

    /**
     * @brief Jitters colour as torchvision's ColorJitter does: the four in a drawn order.
     */
    class ColorJitterTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the jitter.
             * @return The transform; InvalidDescription for a half-range outside its bounds.
             */
            [[nodiscard]] static Result<std::unique_ptr<ColorJitterTransform>> make(
                const ColorJitterSettings& settings) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit ColorJitterTransform(const ColorJitterSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            ColorJitterSettings settings_;
    };
} // namespace SushiAI::Vision::Imaging
