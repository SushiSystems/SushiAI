/**************************************************************************/
/* object_centric_crop_transform.hpp                                      */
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
 * @file object_centric_crop_transform.hpp
 * @brief Declares a crop centred on one of the sample's own objects.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/spatial_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds the crop size range, the jitter of its centre and the object choice. */
    struct ObjectCentricCropSettings
    {
        float scale_min = 0.3f;    /**< Smallest crop side as a fraction of the image's. */
        float scale_max = 1.0f;    /**< Largest crop side fraction, at most 1. */
        float jitter = 0.25f;      /**< Centre shift as a fraction of the crop, in [0, 0.5]. */
        bool favour_rare = false;  /**< Weights an object by 1 over its class's count. */
    };

    /**
     * @brief Crops a window around one object, so small targets fill more of the input.
     *
     * The window keeps the image's aspect ratio and stays inside the image. Without an
     * object it is centred anywhere.
     */
    class ObjectCentricCropTransform final : public SpatialTransform
    {
        public:
            /**
             * @brief Builds the crop.
             * @return The transform; InvalidDescription for a scale range outside (0, 1] or a
             *         jitter outside [0, 0.5].
             */
            [[nodiscard]] static Result<std::unique_ptr<ObjectCentricCropTransform>> make(
                const ObjectCentricCropSettings& settings) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            /** @brief Takes boxes and masks, which it moves with the image. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit ObjectCentricCropTransform(const ObjectCentricCropSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            ObjectCentricCropSettings settings_;

            /// @brief Holds the cropped image before the swap.
            Image image_;

            /// @brief Holds the cropped mask before the swap.
            Image mask_;
    };
} // namespace SushiAI::Vision::Imaging
