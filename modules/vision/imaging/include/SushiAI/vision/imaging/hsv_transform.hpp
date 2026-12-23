/**************************************************************************/
/* hsv_transform.hpp                                                      */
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
 * @file hsv_transform.hpp
 * @brief Declares the hue, saturation and value jitter as a pixel transform of a chain.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/hsv.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/pixel_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Jitters an RGB image by plan_hsv. */
    class HSVTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the jitter.
             * @return The transform; InvalidDescription for settings validate_hsv refuses.
             */
            [[nodiscard]] static Result<std::unique_ptr<HSVTransform>> make(
                const HSVSettings& settings) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit HSVTransform(const HSVSettings& settings) noexcept : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            HSVSettings settings_;

            /// @brief Holds the jittered image before it replaces the input.
            Image image_;
    };
} // namespace SushiAI::Vision::Imaging
