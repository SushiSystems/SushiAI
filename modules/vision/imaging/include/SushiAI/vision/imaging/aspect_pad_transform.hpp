/**************************************************************************/
/* aspect_pad_transform.hpp                                               */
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
 * @file aspect_pad_transform.hpp
 * @brief Declares the fit of a sample into a size, padded to its aspect ratio.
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
    /** @brief Holds where the fitted image sits and what fills the rest. */
    struct AspectPadSettings
    {
        bool random_position = false; /**< Draws the position instead of centring. */
        bool scale_up = true;         /**< Lets the fit enlarge a smaller image. */
        bool replicate = false;       /**< Pads with the nearest edge pixel. */
        std::uint8_t fill_value = 114; /**< Pads with this byte otherwise. */
    };

    /**
     * @brief Resizes a sample to fit within the output, keeping its ratio, and pads it.
     *
     * The mask is resized with nearest sampling and padded with the canvas's void value.
     */
    class AspectPadTransform final : public SpatialTransform
    {
        public:
            /**
             * @brief Builds the fit into @p output.
             * @return The transform; InvalidDescription for a size outside the bounds.
             */
            [[nodiscard]] static Result<std::unique_ptr<AspectPadTransform>> make(
                const AspectPadSettings& settings, ImageSize output) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            /** @brief Takes boxes and masks, which it moves with the image. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings and a size that make() has checked. */
            AspectPadTransform(const AspectPadSettings& settings, ImageSize output) noexcept
                : settings_(settings), output_(output)
            {

            }

            /// @brief Holds the settings.
            AspectPadSettings settings_;

            /// @brief Holds the output size.
            ImageSize output_;

            /// @brief Holds the resized image.
            Image resized_;

            /// @brief Holds the resized mask.
            Image mask_resized_;

            /// @brief Holds the padded image before the swap.
            Image image_;

            /// @brief Holds the padded mask before the swap.
            Image mask_;
    };
} // namespace SushiAI::Vision::Imaging
