/**************************************************************************/
/* min_iou_crop_transform.hpp                                             */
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
 * @file min_iou_crop_transform.hpp
 * @brief Declares the SSD crop that keeps every retained object above a drawn overlap.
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
    /** @brief Holds how crops are drawn. */
    struct MinIoUCropSettings
    {
        float min_side = 0.3f;        /**< Smallest crop side as a fraction of the image's. */
        float max_aspect = 2.0f;      /**< Largest long side over short side. */
        std::int32_t attempts = 50;   /**< Crops tried before the sample stays whole. */
    };

    /**
     * @brief Crops so every object whose centre is inside keeps a drawn minimum overlap.
     *
     * The threshold is drawn from {0, 0.1, 0.3, 0.5, 0.7, 0.9}. A crop is taken when at
     * least one object's centre lies inside it and every such object's intersection over
     * union with the crop meets the threshold; objects with the centre outside are dropped.
     * A sample of no object, or one no attempt fits, stays as it is.
     */
    class MinIoUCropTransform final : public SpatialTransform
    {
        public:
            /**
             * @brief Builds the crop.
             * @return The transform; InvalidDescription for a side fraction outside (0, 1], an
             *         aspect below 1 or no attempt.
             */
            [[nodiscard]] static Result<std::unique_ptr<MinIoUCropTransform>> make(
                const MinIoUCropSettings& settings) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            /** @brief Takes boxes and masks, which it moves with the image. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit MinIoUCropTransform(const MinIoUCropSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            MinIoUCropSettings settings_;

            /// @brief Holds the cropped image before the swap.
            Image image_;

            /// @brief Holds the cropped mask before the swap.
            Image mask_;
    };
} // namespace SushiAI::Vision::Imaging
