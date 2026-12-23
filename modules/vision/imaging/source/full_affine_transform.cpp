/**************************************************************************/
/* full_affine_transform.cpp                                              */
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
 * @file full_affine_transform.cpp
 * @brief Implements the draw of a projective matrix and the warp of pixels, mask and labels.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/full_affine_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "label_mapping.hpp"
#include "warp.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds pi as a float. */
        constexpr float K_PI = 3.14159265358979323846f;

        /** @brief Draws uniformly in [-half, half]. */
        [[nodiscard]] float around_zero(Random& random, float half) noexcept
        {
            return random.uniform(-half, half);
        }

        /** @brief Draws the matrix from source to output, in random_perspective's order. */
        [[nodiscard]] Detail::Matrix3 draw_matrix(const FullAffineSettings& settings,
                                                  ImageSize source, ImageSize output,
                                                  Random& random, float& scale) noexcept
        {
            using Detail::Matrix3;
            const float degree = K_PI / 180.0f;

            const Matrix3 center{1.0f, 0.0f, -0.5f * static_cast<float>(source.width),
                                 0.0f, 1.0f, -0.5f * static_cast<float>(source.height),
                                 0.0f, 0.0f, 1.0f};

            Matrix3 perspective = Detail::identity3();
            perspective[6] = around_zero(random, settings.perspective);
            perspective[7] = around_zero(random, settings.perspective);

            const float angle = around_zero(random, settings.degrees) * degree;
            scale = random.uniform(1.0f - settings.affine.scale, 1.0f + settings.affine.scale);
            const float alpha = scale * std::cos(angle);
            const float beta = scale * std::sin(angle);
            const Matrix3 rotate{alpha, beta, 0.0f, -beta, alpha, 0.0f, 0.0f, 0.0f, 1.0f};

            Matrix3 shear = Detail::identity3();
            shear[1] = std::tan(around_zero(random, settings.shear) * degree);
            shear[3] = std::tan(around_zero(random, settings.shear) * degree);

            const float low = 0.5f - settings.affine.translate;
            const float high = 0.5f + settings.affine.translate;
            Matrix3 translate = Detail::identity3();
            translate[2] = random.uniform(low, high) * static_cast<float>(output.width);
            translate[5] = random.uniform(low, high) * static_cast<float>(output.height);

            return Detail::multiply3(
                translate,
                Detail::multiply3(shear, Detail::multiply3(
                                             rotate, Detail::multiply3(perspective, center))));
        }
    } // namespace

    Status validate_full_affine(const FullAffineSettings& settings) noexcept
    {
        SA_TRY(validate_affine(settings.affine));
        SA_FAIL_IF(!(settings.degrees >= 0.0f && settings.degrees <= 180.0f),
                   StatusCode::InvalidDescription,
                   "validate_full_affine: a rotation half-range of {} is outside [0, 180]",
                   settings.degrees);
        SA_FAIL_IF(!(settings.shear >= 0.0f && settings.shear <= 80.0f),
                   StatusCode::InvalidDescription,
                   "validate_full_affine: a shear half-range of {} is outside [0, 80]",
                   settings.shear);
        SA_FAIL_IF(!(settings.perspective >= 0.0f && settings.perspective <= 0.01f),
                   StatusCode::InvalidDescription,
                   "validate_full_affine: a perspective half-range of {} is outside [0, 0.01]",
                   settings.perspective);
        return Status();
    }

    Result<std::unique_ptr<FullAffineTransform>> FullAffineTransform::make(
        const FullAffineSettings& settings, ImageSize output) noexcept
    {
        SA_TRY(validate_full_affine(settings));
        SA_FAIL_IF(!is_valid_size(output), StatusCode::InvalidDescription,
                   "FullAffineTransform: an output size of {}x{} is outside [1, {}]",
                   output.height, output.width, K_MAX_IMAGE_SIDE);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<FullAffineTransform>(
                new FullAffineTransform(settings, output));
        });
    }

    Status FullAffineTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        float scale = 1.0f;
        const Detail::Matrix3 matrix =
            draw_matrix(settings_, canvas.image.size(), output_, random, scale);
        Detail::Matrix3 inverse{};
        SA_FAIL_IF(!Detail::invert3(matrix, inverse), StatusCode::InvalidDescription,
                   "FullAffineTransform: the drawn matrix has no inverse");

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            const auto source_of = [&inverse](float x, float y)
            {
                return Detail::project(inverse, Point{x, y});
            };

            Detail::warp_bilinear(canvas.image.view(), output_, settings_.affine.border_value,
                                  source_of, image_);
            std::swap(canvas.image, image_);

            if (canvas.mask != nullptr)
            {
                Detail::warp_nearest(canvas.mask->view(), output_, canvas.mask_void_value,
                                     source_of, mask_);
                std::swap(*canvas.mask, mask_);
            }

            Detail::MappedFilter filter;
            filter.scale_x = scale;
            filter.scale_y = scale;
            filter.box = settings_.affine.filter;
            filter.polygon = settings_.affine.polygon_filter;
            canvas.labels = Detail::map_labels(
                canvas.labels,
                [&matrix](const Point& point) { return Detail::project(matrix, point); },
                output_, filter);
            return Status();
        });
    }
    Status FullAffineTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
