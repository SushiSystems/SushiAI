/**************************************************************************/
/* coarse_dropout_transform.hpp                                           */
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
 * @file coarse_dropout_transform.hpp
 * @brief Declares the erasure of several small random rectangles.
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
    /** @brief Holds how many holes are cut and how large. */
    struct CoarseDropoutSettings
    {
        std::int32_t holes_max = 8;  /**< Draws 1 to this many holes. */
        float side_min = 0.05f;      /**< Smallest hole side as a fraction of the image's. */
        float side_max = 0.1f;       /**< Largest hole side fraction, at most 1. */
        std::uint8_t value = 0;      /**< The byte of a hole. */
    };

    /** @brief Cuts several rectangular holes; labels and mask stay. */
    class CoarseDropoutTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the dropout.
             * @return The transform; InvalidDescription for no hole or a side range outside
             *         (0, 1].
             */
            [[nodiscard]] static Result<std::unique_ptr<CoarseDropoutTransform>> make(
                const CoarseDropoutSettings& settings) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit CoarseDropoutTransform(const CoarseDropoutSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            CoarseDropoutSettings settings_;
    };
} // namespace SushiAI::Vision::Imaging
