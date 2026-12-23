/**************************************************************************/
/* policy_operations.cpp                                                  */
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
 * @file policy_operations.cpp
 * @brief Implements each policy operation over the adjustment and warp helpers.
 * @author Mustafa Garip
 */

#include "policy_operations.hpp"

#include <array>
#include <cmath>
#include <utility>

#include "adjustments.hpp"
#include "label_mapping.hpp"
#include "tone_tables.hpp"
#include "warp.hpp"

namespace SushiAI::Vision::Imaging::Detail
{
    namespace
    {
        constexpr float K_RADIANS_PER_DEGREE = 0.017453292519943295f;

        /** @brief Returns the map of a geometric operation about the image's centre. */
        [[nodiscard]] Matrix3 matrix_of(PolicyOperation operation, float value,
                                        ImageSize size) noexcept
        {
            Matrix3 linear = identity3();
            float right = 0.0f;
            float down = 0.0f;
            switch (operation)
            {
                case PolicyOperation::ShearX:
                    linear[1] = value;
                    break;
                case PolicyOperation::ShearY:
                    linear[3] = value;
                    break;
                case PolicyOperation::TranslateX:
                    right = value;
                    break;
                case PolicyOperation::TranslateY:
                    down = value;
                    break;
                default:
                {
                    const float angle = value * K_RADIANS_PER_DEGREE;
                    linear[0] = std::cos(angle);
                    linear[1] = -std::sin(angle);
                    linear[3] = std::sin(angle);
                    linear[4] = std::cos(angle);
                    break;
                }
            }

            const float x = static_cast<float>(size.width) * 0.5f;
            const float y = static_cast<float>(size.height) * 0.5f;
            Matrix3 to_centre = identity3();
            to_centre[2] = -x;
            to_centre[5] = -y;
            Matrix3 back = identity3();
            back[2] = x + right;
            back[5] = y + down;
            return multiply3(back, multiply3(linear, to_centre));
        }

        /** @brief Warps image, mask and labels by @p forward. */
        void warp_canvas(const Matrix3& forward, std::uint8_t fill, SampleCanvas& canvas,
                         PolicyScratch& scratch)
        {
            Matrix3 inverse{};
            if (!invert3(forward, inverse))
                return;

            const ImageSize size = canvas.image.size();
            // Pixel centres sit half a pixel in from the labels' continuous coordinates.
            const auto source_of = [&inverse](float x, float y)
            {
                const Point from = project(inverse, Point{x + 0.5f, y + 0.5f});
                return Point{from.x - 0.5f, from.y - 0.5f};
            };
            warp_bilinear(canvas.image.view(), size, fill, source_of, scratch.image);
            std::swap(canvas.image, scratch.image);
            if (canvas.mask != nullptr)
            {
                warp_nearest(canvas.mask->view(), size, canvas.mask_void_value, source_of,
                             scratch.mask);
                std::swap(*canvas.mask, scratch.mask);
            }
            canvas.labels = map_labels(
                canvas.labels, [&forward](const Point& point) { return project(forward, point); },
                size, MappedFilter{});
        }

        /** @brief Passes every channel through one table. */
        void apply_table(Image& image, const ByteTable& table) noexcept
        {
            std::array<ByteTable, K_MAX_CHANNELS> tables;
            tables.fill(table);
            apply_tables(image, tables);
        }
    } // namespace

    bool is_geometric(PolicyOperation operation) noexcept
    {
        return operation == PolicyOperation::ShearX || operation == PolicyOperation::ShearY ||
               operation == PolicyOperation::TranslateX ||
               operation == PolicyOperation::TranslateY || operation == PolicyOperation::Rotate;
    }

    void apply_operation(PolicyOperation operation, float value, SampleCanvas& canvas,
                         std::uint8_t fill, PolicyScratch& scratch)
    {
        Image& image = canvas.image;
        const bool is_rgb = image.channels() == K_RGB_CHANNELS;
        if (is_geometric(operation))
        {
            warp_canvas(matrix_of(operation, value, image.size()), fill, canvas, scratch);
            return;
        }

        std::array<ByteTable, K_MAX_CHANNELS> tables;
        switch (operation)
        {
            case PolicyOperation::Brightness:
                adjust_brightness(image, 1.0f + value);
                break;
            case PolicyOperation::Color:
                if (is_rgb)
                    adjust_saturation(image, 1.0f + value);
                break;
            case PolicyOperation::Contrast:
                adjust_contrast(image, 1.0f + value);
                break;
            case PolicyOperation::Sharpness:
                sharpen(image.view(), 1.0f + value, scratch.image);
                std::swap(image, scratch.image);
                break;
            case PolicyOperation::Posterize:
                apply_table(image, posterize_table(static_cast<std::int32_t>(value)));
                break;
            case PolicyOperation::Solarize:
                apply_table(image, solarize_table(static_cast<std::int32_t>(value)));
                break;
            case PolicyOperation::AutoContrast:
                auto_contrast_tables(image.view(), tables);
                apply_tables(image, tables);
                break;
            case PolicyOperation::Equalize:
                equalize_tables(image.view(), tables);
                apply_tables(image, tables);
                break;
            default:
                break;
        }
    }
} // namespace SushiAI::Vision::Imaging::Detail
