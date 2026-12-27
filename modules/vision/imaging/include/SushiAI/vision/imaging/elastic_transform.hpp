/**************************************************************************/
/* elastic_transform.hpp                                                  */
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
 * @file elastic_transform.hpp
 * @brief Declares the smooth random displacement field of Simard et al.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/spatial_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds the strength and the smoothness of the displacement. */
    struct ElasticSettings
    {
        float alpha = 40.0f;            /**< Scale of the displacement in pixels, not below 0. */
        float sigma = 6.0f;             /**< Gaussian smoothing in pixels, at least 1. */
        std::uint8_t border_value = 114; /**< Byte read outside the image. */
    };

    /**
     * @brief Displaces each output pixel by a Gaussian-smoothed random field.
     *
     * The field is uniform noise in [-alpha, alpha], drawn and smoothed on a grid of step
     * max(1, sigma / 2) and read bilinearly. Polygon vertices and box edges move by the
     * inverse of the field, found by fixed-point iteration. An edge of a polygon is first split
     * into pieces of at most half a grid step, so the outline bends with the image.
     */
    class ElasticTransform final : public SpatialTransform
    {
        public:
            /**
             * @brief Builds the displacement.
             * @return The transform; InvalidDescription for an alpha below 0 or a sigma below 1.
             */
            [[nodiscard]] static Result<std::unique_ptr<ElasticTransform>> make(
                const ElasticSettings& settings) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            /** @brief Takes boxes and masks, which it moves with the image. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit ElasticTransform(const ElasticSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /** @brief Draws and smooths the two fields for an image of @p size. */
            void draw_field(ImageSize size, Random& random);

            /// @brief Holds the settings.
            ElasticSettings settings_;

            /// @brief Counts the columns of the field grid.
            std::int32_t columns_ = 0;

            /// @brief Counts the rows of the field grid.
            std::int32_t rows_ = 0;

            /// @brief Holds the grid step in pixels.
            float step_ = 1.0f;

            /// @brief Holds the horizontal displacement of every grid node.
            std::vector<float> dx_;

            /// @brief Holds the vertical displacement of every grid node.
            std::vector<float> dy_;

            /// @brief Holds one smoothing pass of a field.
            std::vector<float> pass_;

            /// @brief Holds the smoothing weights of the field.
            std::vector<float> kernel_;

            /// @brief Holds the warped image before the swap.
            Image image_;

            /// @brief Holds the warped mask before the swap.
            Image mask_;
    };
} // namespace SushiAI::Vision::Imaging
