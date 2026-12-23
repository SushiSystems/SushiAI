/**************************************************************************/
/* random_erasing_transform.hpp                                           */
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
 * @file random_erasing_transform.hpp
 * @brief Declares the erasure of one random rectangle of an image.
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
    /** @brief Names what an erased rectangle holds. */
    enum class EraseFill : std::uint8_t
    {
        Constant, /**< One byte. */
        Mean,     /**< The image's mean of each channel. */
        Noise     /**< Uniform random bytes. */
    };

    /** @brief Holds the ranges of the rectangle (Zhong et al.; torchvision's defaults). */
    struct RandomErasingSettings
    {
        float area_min = 0.02f;    /**< Smallest area fraction. */
        float area_max = 0.33f;    /**< Largest area fraction, below 1. */
        float ratio_min = 0.3f;    /**< Smallest height over width. */
        float ratio_max = 3.3f;    /**< Largest height over width. */
        EraseFill fill = EraseFill::Constant; /**< What replaces the pixels. */
        std::uint8_t value = 114;  /**< The byte of EraseFill::Constant. */
    };

    /** @brief Erases one rectangle of random area and ratio; labels and mask stay. */
    class RandomErasingTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the erasure.
             * @return The transform; InvalidDescription for an area range outside (0, 1) or an
             *         empty ratio range.
             */
            [[nodiscard]] static Result<std::unique_ptr<RandomErasingTransform>> make(
                const RandomErasingSettings& settings) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit RandomErasingTransform(const RandomErasingSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            RandomErasingSettings settings_;
    };
} // namespace SushiAI::Vision::Imaging
