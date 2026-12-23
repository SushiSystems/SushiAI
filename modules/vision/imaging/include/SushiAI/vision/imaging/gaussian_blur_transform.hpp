/**************************************************************************/
/* gaussian_blur_transform.hpp                                            */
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
 * @file gaussian_blur_transform.hpp
 * @brief Declares the Gaussian blur of a random sigma.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/pixel_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds the range of the blur's sigma in pixels (DeiT-III's 0.1 to 2). */
    struct GaussianBlurSettings
    {
        float sigma_min = 0.1f; /**< Smallest sigma, above 0. */
        float sigma_max = 2.0f; /**< Largest sigma, at most 50. */
    };

    /** @brief Blurs with a separable Gaussian kernel, edges clamped. */
    class GaussianBlurTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the blur.
             * @return The transform; InvalidDescription for a sigma range outside (0, 50].
             */
            [[nodiscard]] static Result<std::unique_ptr<GaussianBlurTransform>> make(
                const GaussianBlurSettings& settings) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit GaussianBlurTransform(const GaussianBlurSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            GaussianBlurSettings settings_;

            /// @brief Holds the horizontally blurred image.
            std::vector<float> across_;

            /// @brief Holds the weights of the drawn blur.
            std::vector<float> kernel_;
    };
} // namespace SushiAI::Vision::Imaging
