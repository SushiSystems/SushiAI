/**************************************************************************/
/* random_resized_crop_transform.hpp                                      */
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
 * @file random_resized_crop_transform.hpp
 * @brief Declares the random resized crop with a chosen or drawn interpolation kernel.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/spatial_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Names the kernel a crop is resized with. */
    enum class Interpolation : std::uint8_t
    {
        Bilinear, /**< Two taps per axis. */
        Bicubic,  /**< Keys cubic, four taps per axis. */
        Area,     /**< The mean of the covered source area. */
        Random    /**< One of the three, drawn per sample. */
    };

    /** @brief Holds the ranges of the crop's area and aspect ratio. */
    struct RandomResizedCropSettings
    {
        float scale_min = 0.08f;         /**< Smallest area fraction of the source. */
        float scale_max = 1.0f;          /**< Largest area fraction, at most 1. */
        float ratio_min = 3.0f / 4.0f;   /**< Smallest width over height. */
        float ratio_max = 4.0f / 3.0f;   /**< Largest width over height. */
        Interpolation interpolation = Interpolation::Bilinear; /**< The resize kernel. */
    };

    /**
     * @brief Crops a random area and aspect ratio and resizes it to the output size.
     *
     * Ten attempts draw an area and a log-uniform ratio; when none fits, the largest central
     * crop of a ratio within the range is taken, as torchvision does.
     */
    class RandomResizedCropTransform final : public SpatialTransform
    {
        public:
            /**
             * @brief Builds the crop.
             * @return The transform; InvalidDescription for a range outside (0, 1] or an empty
             *         ratio range, or a size outside the bounds of an image.
             */
            [[nodiscard]] static Result<std::unique_ptr<RandomResizedCropTransform>> make(
                const RandomResizedCropSettings& settings, ImageSize output) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            /** @brief Takes boxes and masks, which it moves with the image. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings and a size that make() has checked. */
            RandomResizedCropTransform(const RandomResizedCropSettings& settings,
                                       ImageSize output) noexcept
                : settings_(settings), output_(output)
            {

            }

            /// @brief Holds the settings.
            RandomResizedCropSettings settings_;

            /// @brief Holds the output size.
            ImageSize output_;

            /// @brief Holds the cropped pixels.
            Image crop_;

            /// @brief Holds the cropped mask.
            Image mask_crop_;

            /// @brief Holds the resized image before it replaces the canvas image.
            Image image_;

            /// @brief Holds the resized mask before it replaces the canvas mask.
            Image mask_;
    };
} // namespace SushiAI::Vision::Imaging
