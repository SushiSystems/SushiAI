/**************************************************************************/
/* elastic_transform.cpp                                                  */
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
 * @file elastic_transform.cpp
 * @brief Implements the displacement field, its smoothing and the warps that read it.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/elastic_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "gaussian_kernel.hpp"
#include "label_mapping.hpp"
#include "warp.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds the fixed-point steps that invert the field for a label point. */
        constexpr std::int32_t K_INVERSE_STEPS = 4;

        /** @brief Holds a grid of displacements and the step between its nodes. */
        struct Field
        {
            const std::vector<float>& values; /**< rows * columns values. */
            std::int32_t columns;             /**< Grid columns, at least 2. */
            std::int32_t rows;                /**< Grid rows, at least 2. */
            float step;                       /**< Pixels between two nodes. */

            /** @brief Reads the field bilinearly at a pixel position. */
            [[nodiscard]] float at(float x, float y) const noexcept
            {
                const float gx = std::clamp(x / step, 0.0f, static_cast<float>(columns - 1));
                const float gy = std::clamp(y / step, 0.0f, static_cast<float>(rows - 1));
                const std::int32_t x0 = std::min(static_cast<std::int32_t>(gx), columns - 2);
                const std::int32_t y0 = std::min(static_cast<std::int32_t>(gy), rows - 2);
                const float fx = gx - static_cast<float>(x0);
                const float fy = gy - static_cast<float>(y0);
                const float* const line = values.data() + y0 * columns + x0;
                const float upper = (1.0f - fx) * line[0] + fx * line[1];
                const float lower = (1.0f - fx) * line[columns] + fx * line[columns + 1];
                return (1.0f - fy) * upper + fy * lower;
            }
        };

        /** @brief Convolves a grid with a kernel along one axis, clamping at the edges. */
        void smooth_axis(const std::vector<float>& input, std::int32_t columns, std::int32_t rows,
                         const std::vector<float>& kernel, bool across, std::vector<float>& output)
        {
            const auto radius = static_cast<std::int32_t>(kernel.size() / 2);
            output.resize(input.size());

            for (std::int32_t y = 0; y < rows; ++y)
            {
                for (std::int32_t x = 0; x < columns; ++x)
                {
                    float sum = 0.0f;
                    for (std::int32_t k = -radius; k <= radius; ++k)
                    {
                        const std::int32_t sx = across ? std::clamp(x + k, 0, columns - 1) : x;
                        const std::int32_t sy = across ? y : std::clamp(y + k, 0, rows - 1);
                        sum += kernel[static_cast<std::size_t>(k + radius)] *
                               input[static_cast<std::size_t>(sy * columns + sx)];
                    }
                    output[static_cast<std::size_t>(y * columns + x)] = sum;
                }
            }
        }

        /** @brief Splits every edge of every outline into pieces of at most @p longest_edge. */
        void subdivide_outlines(Labels& labels, float longest_edge)
        {
            for (std::size_t i = 0; i < labels.size(); ++i)
                for (Polygon& part : labels.outline(i))
                    part = subdivide_polygon(part, longest_edge);
        }
    } // namespace

    Result<std::unique_ptr<ElasticTransform>> ElasticTransform::make(
        const ElasticSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.alpha >= 0.0f) || !(settings.sigma >= 1.0f),
                   StatusCode::InvalidDescription,
                   "Elastic: an alpha of {} must not be below 0 and a sigma of {} not below 1",
                   settings.alpha, settings.sigma);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<ElasticTransform>(new ElasticTransform(settings));
        });
    }

    void ElasticTransform::draw_field(ImageSize size, Random& random)
    {
        step_ = std::max(1.0f, std::floor(settings_.sigma * 0.5f));
        columns_ = static_cast<std::int32_t>(std::ceil(size.width / step_)) + 2;
        rows_ = static_cast<std::int32_t>(std::ceil(size.height / step_)) + 2;

        Detail::gaussian_kernel(settings_.sigma / step_, kernel_);
        const auto count = static_cast<std::size_t>(columns_) * static_cast<std::size_t>(rows_);

        for (std::vector<float>* field : {&dx_, &dy_})
        {
            field->resize(count);
            for (float& value : *field)
                value = random.uniform(-settings_.alpha, settings_.alpha);

            smooth_axis(*field, columns_, rows_, kernel_, true, pass_);
            smooth_axis(pass_, columns_, rows_, kernel_, false, *field);
        }
    }

    Status ElasticTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            const ImageSize size = canvas.image.size();
            draw_field(size, random);
            const Field across{dx_, columns_, rows_, step_};
            const Field down{dy_, columns_, rows_, step_};
            const auto source_of = [&](float x, float y)
            {
                return Point{x + across.at(x, y), y + down.at(x, y)};
            };

            Detail::warp_bilinear(canvas.image.view(), size, settings_.border_value, source_of,
                                  image_);
            std::swap(canvas.image, image_);
            if (canvas.mask != nullptr)
            {
                Detail::warp_nearest(canvas.mask->view(), size, canvas.mask_void_value,
                                     source_of, mask_);
                std::swap(*canvas.mask, mask_);
            }

            // The field bends an edge between two nodes, and only a vertex can follow it.
            subdivide_outlines(canvas.labels, 0.5f * step_);
            canvas.labels = Detail::map_labels(
                canvas.labels,
                [&](const Point& point)
                {
                    Point moved = point;
                    for (std::int32_t i = 0; i < K_INVERSE_STEPS; ++i)
                        moved = Point{point.x - across.at(moved.x, moved.y),
                                      point.y - down.at(moved.x, moved.y)};
                    return moved;
                },
                size, Detail::MappedFilter{});
            return Status();
        });
    }
    Status ElasticTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
