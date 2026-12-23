/**************************************************************************/
/* tone_transform.hpp                                                     */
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
 * @file tone_transform.hpp
 * @brief Declares the per-channel tone curves: gamma, autocontrast, equalize and two more.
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
    /** @brief Names a tone curve; each maps a channel's bytes through one table. */
    enum class ToneOperation : std::uint8_t
    {
        Gamma,        /**< 255 (v / 255)^g with a drawn g. */
        AutoContrast, /**< Stretches the channel's least and largest byte to 0 and 255. */
        Equalize,     /**< PIL's histogram equalisation. */
        Posterize,    /**< Keeps a drawn count of high bits. */
        Solarize      /**< Inverts every byte at or above a threshold. */
    };

    /** @brief Holds the operation and the ranges it draws from. */
    struct ToneSettings
    {
        ToneOperation operation = ToneOperation::Gamma; /**< The curve. */
        float gamma_min = 0.7f;       /**< Smallest gamma, above 0. */
        float gamma_max = 1.5f;       /**< Largest gamma. */
        std::int32_t bits_min = 4;    /**< Fewest bits posterize keeps, [1, 8]. */
        std::int32_t threshold = 128; /**< Solarize's threshold, [0, 256]. */
    };

    /** @brief Applies one tone curve to every channel of an image. */
    class ToneTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the curve.
             * @return The transform; InvalidDescription for a range outside its bounds.
             */
            [[nodiscard]] static Result<std::unique_ptr<ToneTransform>> make(
                const ToneSettings& settings) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit ToneTransform(const ToneSettings& settings) noexcept : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            ToneSettings settings_;
    };
} // namespace SushiAI::Vision::Imaging
