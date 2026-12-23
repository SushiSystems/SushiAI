/**************************************************************************/
/* motion_blur_transform.hpp                                              */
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
 * @file motion_blur_transform.hpp
 * @brief Declares the blur along a random line, as camera motion leaves.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/pixel_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds the longest kernel; lengths are odd and drawn from 3 to it. */
    struct MotionBlurSettings
    {
        std::int32_t length_max = 7; /**< Odd, in [3, 63]. */
    };

    /** @brief Averages each pixel with its neighbours along a line of random angle. */
    class MotionBlurTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the blur.
             * @return The transform; InvalidDescription for a length that is even or outside
             *         [3, 63].
             */
            [[nodiscard]] static Result<std::unique_ptr<MotionBlurTransform>> make(
                const MotionBlurSettings& settings) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit MotionBlurTransform(const MotionBlurSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            MotionBlurSettings settings_;

            /// @brief Holds the blurred image before the swap.
            Image image_;
    };
} // namespace SushiAI::Vision::Imaging
