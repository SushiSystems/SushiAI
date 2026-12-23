/**************************************************************************/
/* sensor_noise_transform.hpp                                             */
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
 * @file sensor_noise_transform.hpp
 * @brief Declares the read, shot and impulse noise of a camera sensor.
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
    /** @brief Holds the largest strength of each noise; 0 leaves one out. */
    struct SensorNoiseSettings
    {
        float gaussian_max = 10.0f;   /**< Largest read-noise deviation in bytes, [0, 128]. */
        float shot_max = 0.0f;        /**< Largest shot gain: variance = gain * value, [0, 16]. */
        float salt_pepper_max = 0.0f; /**< Largest fraction of impulse pixels, [0, 0.5]. */
    };

    /**
     * @brief Adds Gaussian read noise, a Gaussian approximation of shot noise and impulses.
     */
    class SensorNoiseTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the noise.
             * @return The transform; InvalidDescription for a strength outside its bounds.
             */
            [[nodiscard]] static Result<std::unique_ptr<SensorNoiseTransform>> make(
                const SensorNoiseSettings& settings) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit SensorNoiseTransform(const SensorNoiseSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            SensorNoiseSettings settings_;
    };
} // namespace SushiAI::Vision::Imaging
