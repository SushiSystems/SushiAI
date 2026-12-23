/**************************************************************************/
/* view_transform.hpp                                                     */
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
 * @file view_transform.hpp
 * @brief Declares the host transforms into a view and from its outputs back to the image.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>

namespace SushiAI
{
    namespace Vision::Inference
    {
        /** @brief Refers to a batch of host images [count, height, width, channels]. */
        struct ImageBatch
        {
            SushiRuntime::span<const float> values; /**< The pixels, image after image. */
            std::int64_t count = 0;                 /**< Images in the batch. */
            Imaging::ImageSize size;                /**< Rows and columns of each image. */
            std::int32_t channels = 0;              /**< Channels, innermost. */
        };

        /**
         * @brief Writes @p images resized to @p size between pixel centres, mirrored when
         *        @p flipped.
         * @param view Receives [count, size.height, size.width, channels]; replaced.
         * @return InvalidDescription unless the batch holds the values of its shape and both
         *         sizes are valid image sizes.
         */
        [[nodiscard]] Status make_view(const ImageBatch& images, Imaging::ImageSize size,
                                       bool flipped, std::vector<float>& view) noexcept;

        /**
         * @brief Maps `[n, 6]` rows from pixels of a view of size @p view, mirrored when
         *        @p flipped, into pixels of the image of size @p image.
         */
        void restore_view_rows(std::vector<float>& rows, Imaging::ImageSize view,
                               Imaging::ImageSize image, bool flipped) noexcept;

        /**
         * @brief Writes the [height, width, classes] map of a view, unmirrored and resized to
         *        @p image, into @p restored.
         * @pre @p map holds view.height * view.width * classes values; both sizes are valid.
         */
        void restore_view_map(SushiRuntime::span<const float> map, Imaging::ImageSize view,
                              std::int32_t classes, Imaging::ImageSize image, bool flipped,
                              std::vector<float>& restored) noexcept;

    } // namespace Vision::Inference
} // namespace SushiAI
