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
 * @brief Implements the random projective warp of an image, its mask and its labels.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/full_affine_transform.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "outline_bounds.hpp"
#include "visible_object.hpp"
#include "warp.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        using Detail::Matrix3;
        using Detail::multiply3;

        /** @brief Holds the radians of one degree. */
        constexpr float K_RADIANS = 3.14159265358979323846f / 180.0f;

        /** @brief Holds a source position no neighbour of which lies inside an image. */
        constexpr Point K_NOWHERE{-std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity()};

        /** @brief Holds what one warp draws, in draw order. */
        struct WarpDraw
        {
            float scale = 1.0f;         /**< The scale. */
            float translate_x = 0.0f;   /**< The output x of the source centre, in pixels. */
            float translate_y = 0.0f;   /**< The output y of the source centre, in pixels. */
            float angle = 0.0f;         /**< The rotation, in radians. */
            float shear = 0.0f;         /**< The tangent of the shear angle. */
            float perspective_x = 0.0f; /**< The first term of the last matrix row. */
            float perspective_y = 0.0f; /**< The second term of the last matrix row. */
        };

        /** @brief Returns a translation. */
        [[nodiscard]] Matrix3 translation(float x, float y) noexcept
        {
            return Matrix3{1.0f, 0.0f, x, 0.0f, 1.0f, y, 0.0f, 0.0f, 1.0f};
        }

        /** @brief Returns a scale of both axes. */
        [[nodiscard]] Matrix3 scaling(float scale) noexcept
        {
            return Matrix3{scale, 0.0f, 0.0f, 0.0f, scale, 0.0f, 0.0f, 0.0f, 1.0f};
        }

        /** @brief Returns a turn about the origin. */
        [[nodiscard]] Matrix3 rotation(float angle) noexcept
        {
            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);
            return Matrix3{cosine, -sine, 0.0f, sine, cosine, 0.0f, 0.0f, 0.0f, 1.0f};
        }

        /** @brief Returns the shear x + slope * y. */
        [[nodiscard]] Matrix3 shearing(float slope) noexcept
        {
            return Matrix3{1.0f, slope, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        }

        /** @brief Returns the projective map whose last row is (x, y, 1). */
        [[nodiscard]] Matrix3 perspective(float x, float y) noexcept
        {
            return Matrix3{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, x, y, 1.0f};
        }

        /** @brief Returns the product of matrices, the last one applied to a point first. */
        template <std::size_t Count>
        [[nodiscard]] Matrix3 product(const std::array<Matrix3, Count>& factors) noexcept
        {
            Matrix3 result = factors[0];
            for (std::size_t i = 1; i < Count; ++i)
                result = multiply3(result, factors[i]);

            return result;
        }

        /** @brief Returns T S R H P C, the map of a source point to the output. */
        [[nodiscard]] Matrix3 to_output(const WarpDraw& draw, ImageSize source) noexcept
        {
            const float centre_x = static_cast<float>(source.width) / 2.0f;
            const float centre_y = static_cast<float>(source.height) / 2.0f;
            return product(std::array<Matrix3, 6>{
                translation(draw.translate_x, draw.translate_y), scaling(draw.scale),
                rotation(draw.angle), shearing(draw.shear),
                perspective(draw.perspective_x, draw.perspective_y),
                translation(-centre_x, -centre_y)});
        }

        /** @brief Returns the inverse of to_output: the inverse factors in reverse order. */
        [[nodiscard]] Matrix3 to_source(const WarpDraw& draw, ImageSize source) noexcept
        {
            const float centre_x = static_cast<float>(source.width) / 2.0f;
            const float centre_y = static_cast<float>(source.height) / 2.0f;
            return product(std::array<Matrix3, 6>{
                translation(centre_x, centre_y),
                perspective(-draw.perspective_x, -draw.perspective_y), shearing(-draw.shear),
                rotation(-draw.angle), scaling(1.0f / draw.scale),
                translation(-draw.translate_x, -draw.translate_y)});
        }

        /** @brief Returns the image of a point, or nothing when it lies behind the view. */
        [[nodiscard]] std::optional<Point> map_in_view(const Matrix3& matrix,
                                                       const Point& point) noexcept
        {
            const float depth = matrix[6] * point.x + matrix[7] * point.y + matrix[8];
            if (!(depth > 0.0f))
                return std::nullopt;

            return Detail::project(matrix, point);
        }

        /** @brief Maps every vertex of a polygon; false when one lies behind the view. */
        [[nodiscard]] bool map_in_view(const Matrix3& matrix, Polygon& polygon) noexcept
        {
            for (Point& point : polygon)
            {
                const std::optional<Point> mapped = map_in_view(matrix, point);
                if (!mapped)
                    return false;

                point = *mapped;
            }

            return true;
        }

        /** @brief Returns one object warped, or nothing when part of it lies behind the view. */
        [[nodiscard]] std::optional<Detail::WarpedObject> warp_object(const Labels& labels,
                                                                      std::size_t index,
                                                                      const Matrix3& matrix)
        {
            const PixelBox& box = labels.boxes()[index];
            Outline corners{Polygon{Point{box.x1, box.y1}, Point{box.x2, box.y1},
                                    Point{box.x2, box.y2}, Point{box.x1, box.y2}}};
            if (!map_in_view(matrix, corners.front()))
                return std::nullopt;

            Detail::WarpedObject object;
            object.class_id = labels.classes()[index];
            object.box = Detail::bounds_of(corners);
            object.reference = object.box;
            object.outline = labels.outlines()[index];
            for (Polygon& part : object.outline)
                if (!map_in_view(matrix, part))
                    return std::nullopt;

            return object;
        }

        /** @brief Returns InvalidDescription unless a half-range lies in [0, @p largest]. */
        [[nodiscard]] Status check_range(float value, float largest, const char* name) noexcept
        {
            SA_FAIL_IF(!(value >= 0.0f && value <= largest), StatusCode::InvalidDescription,
                       "validate_full_affine: a {} half-range of {} must be in [0, {}]", name,
                       value, largest);

            return Status();
        }

        /** @brief Draws one warp of checked settings, in the order the settings declare. */
        [[nodiscard]] WarpDraw draw_warp(const FullAffineSettings& settings, ImageSize output,
                                         Random& random) noexcept
        {
            const auto draw_around = [&random](float centre, float half_range)
            {
                return random.uniform(centre - half_range, centre + half_range);
            };

            WarpDraw draw;
            draw.scale = draw_around(1.0f, settings.affine.scale);
            draw.translate_x =
                draw_around(0.5f, settings.affine.translate) * static_cast<float>(output.width);
            draw.translate_y =
                draw_around(0.5f, settings.affine.translate) * static_cast<float>(output.height);
            draw.angle = draw_around(0.0f, settings.degrees) * K_RADIANS;
            draw.shear = std::tan(draw_around(0.0f, settings.shear) * K_RADIANS);
            draw.perspective_x = draw_around(0.0f, settings.perspective);
            draw.perspective_y = draw_around(0.0f, settings.perspective);
            return draw;
        }
    } // namespace

    Status validate_full_affine(const FullAffineSettings& settings) noexcept
    {
        SA_TRY(validate_affine(settings.affine));
        SA_TRY(check_range(settings.degrees, 180.0f, "degrees"));
        SA_TRY(check_range(settings.shear, 80.0f, "shear"));
        return check_range(settings.perspective, 0.01f, "perspective");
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
            return std::unique_ptr<FullAffineTransform>(new FullAffineTransform(settings, output));
        });
    }

    Status FullAffineTransform::apply(SampleCanvas& canvas, Random& random) noexcept
    {
        const ImageSize source = canvas.image.size();
        SA_FAIL_IF(!is_valid_size(source), StatusCode::InvalidDescription,
                   "FullAffineTransform: an image of {}x{} is outside [1, {}]", source.height,
                   source.width, K_MAX_IMAGE_SIDE);

        const WarpDraw draw = draw_warp(settings_, output_, random);

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            const Matrix3 inverse = to_source(draw, source);
            const auto source_of = [&inverse](float x, float y)
            {
                return map_in_view(inverse, Point{x, y}).value_or(K_NOWHERE);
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

            const Matrix3 forward = to_output(draw, source);
            const Detail::OutputFrame frame{output_, settings_.affine.filter,
                                            settings_.affine.polygon_filter};
            Labels kept;
            kept.reserve(canvas.labels.size());
            for (std::size_t i = 0; i < canvas.labels.size(); ++i)
                if (const auto object = warp_object(canvas.labels, i, forward))
                    Detail::add_visible_object(kept, *object, frame);

            canvas.labels = std::move(kept);
            return Status();
        });
    }

    Status FullAffineTransform::check_content(const SampleContent&) const noexcept
    {
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
