/**************************************************************************/
/* view_transform.cpp                                                     */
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
 * @file view_transform.cpp
 * @brief Implements the resize and the mirroring of the views of test-time augmentation.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#include <SushiAI/vision/inference/view_transform.hpp>

#include <algorithm>
#include <cstddef>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>
#include <SushiAI/vision/imaging/resize.hpp>

namespace SushiAI
{
    namespace Vision::Inference
    {
        namespace
        {
            /** @brief Reverses the columns of each row of an [height, width, channels] image. */
            void mirror_columns(float* image, Imaging::ImageSize size,
                                std::int32_t channels) noexcept
            {
                for (std::int32_t y = 0; y < size.height; ++y)
                {
                    float* const row =
                        image + static_cast<std::size_t>(y) * size.width * channels;
                    for (std::int32_t x = 0; x < size.width / 2; ++x)
                    {
                        std::swap_ranges(row + static_cast<std::size_t>(x) * channels,
                                         row + static_cast<std::size_t>(x + 1) * channels,
                                         row + static_cast<std::size_t>(size.width - 1 - x)
                                                   * channels);
                    }
                }
            }

            /** @brief Returns the values one image of @p size and @p channels holds. */
            [[nodiscard]] std::size_t image_values(Imaging::ImageSize size,
                                                   std::int32_t channels) noexcept
            {
                return static_cast<std::size_t>(size.height) * size.width * channels;
            }
        } // namespace

        Status make_view(const ImageBatch& images, Imaging::ImageSize size, bool flipped,
                         std::vector<float>& view) noexcept
        {
            SA_FAIL_IF(!Imaging::is_valid_size(images.size) || !Imaging::is_valid_size(size),
                       StatusCode::InvalidDescription,
                       "a view of {} by {} cannot be made from images of {} by {}", size.height,
                       size.width, images.size.height, images.size.width);
            const std::size_t from = image_values(images.size, images.channels);
            SA_FAIL_IF(images.count < 1 || images.channels < 1 ||
                           images.values.size() != from * static_cast<std::size_t>(images.count),
                       StatusCode::InvalidDescription,
                       "{} values are not {} images of {} by {} with {} channels",
                       images.values.size(), images.count, images.size.height,
                       images.size.width, images.channels);

            const std::size_t to = image_values(size, images.channels);
            view.resize(to * static_cast<std::size_t>(images.count));
            for (std::int64_t n = 0; n < images.count; ++n)
            {
                const float* const source = images.values.data() + n * from;
                float* const destination = view.data() + n * to;
                Imaging::resize_bilinear_floats(source, images.size, images.channels, size,
                                                destination);
                if (flipped)
                    mirror_columns(destination, size, images.channels);
            }
            return Status();
        }

        void restore_view_rows(std::vector<float>& rows, Imaging::ImageSize view,
                               Imaging::ImageSize image, bool flipped) noexcept
        {
            const float across = static_cast<float>(image.width) / view.width;
            const float down = static_cast<float>(image.height) / view.height;
            for (std::size_t at = 0; at + Detect::K_DETECTION_VALUES <= rows.size();
                 at += Detect::K_DETECTION_VALUES)
            {
                float* const row = rows.data() + at;
                if (flipped)
                {
                    const float left = static_cast<float>(view.width) - row[2];
                    row[2] = static_cast<float>(view.width) - row[0];
                    row[0] = left;
                }
                row[0] *= across;
                row[1] *= down;
                row[2] *= across;
                row[3] *= down;
            }
        }

        void restore_view_map(SushiRuntime::span<const float> map, Imaging::ImageSize view,
                              std::int32_t classes, Imaging::ImageSize image, bool flipped,
                              std::vector<float>& restored) noexcept
        {
            restored.resize(image_values(image, classes));
            Imaging::resize_bilinear_floats(map.data(), view, classes, image, restored.data());
            if (flipped)
                mirror_columns(restored.data(), image, classes);
        }

    } // namespace Vision::Inference
} // namespace SushiAI
