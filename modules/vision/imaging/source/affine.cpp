/**************************************************************************/
/* affine.cpp                                                             */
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
 * @file affine.cpp
 * @brief Implements the random scale and translation: its draws, the image and the labels.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/affine.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <SushiAI/failure/check.hpp>

#include "bilinear.hpp"
#include "visible_object.hpp"

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Marks a neighbour that lies outside the source. */
        constexpr std::int32_t K_OUTSIDE = -1;

        /** @brief Holds the two source indices one output index blends and their weight. */
        struct Tap
        {
            std::int32_t first = K_OUTSIDE;  /**< The index at or before the position. */
            std::int32_t second = K_OUTSIDE; /**< The index after it. */
            std::uint32_t second_weight = 0; /**< The weight of second, up to K_WEIGHT_ONE. */
        };

        /** @brief Returns the tap of every output index of one axis, by the inverse of the map. */
        [[nodiscard]] std::vector<Tap> make_taps(std::int32_t output, std::int32_t source,
                                                 double scale, double offset)
        {
            const auto inside_or_marked = [source](std::int32_t index)
            {
                return index >= 0 && index < source ? index : K_OUTSIDE;
            };

            std::vector<Tap> taps(static_cast<std::size_t>(output));
            for (std::int32_t i = 0; i < output; ++i)
            {
                const double position = (i - offset) / scale;
                const double below = std::floor(position);

                // Past these ends both neighbours are outside, so the exact index has no effect.
                const auto first = static_cast<std::int32_t>(
                    std::clamp(below, -2.0, static_cast<double>(source)));

                taps[static_cast<std::size_t>(i)] =
                    Tap{inside_or_marked(first), inside_or_marked(first + 1),
                        Detail::to_weight(position - below)};
            }

            return taps;
        }

        /** @brief Reads the pixels of one source row, or the border value where there is none. */
        class RowReader final
        {
            public:
                /** @brief Constructs a reader of row @p y, which may be K_OUTSIDE. */
                RowReader(ImageView source, std::int32_t y, std::uint8_t border) noexcept
                    : row_(y == K_OUTSIDE ? nullptr : source.row(y)),
                      channels_(source.channels()), border_(border)
                {

                }

                /** @brief Returns the weighted sum of the two neighbours of a tap in the row. */
                [[nodiscard]] std::uint32_t blend(const Tap& tap,
                                                  std::int32_t channel) const noexcept
                {
                    return Detail::blend_pair(level(tap.first, channel),
                                              level(tap.second, channel), tap.second_weight);
                }

            private:
                /** @brief Returns one level, the border value for a pixel outside the source. */
                [[nodiscard]] std::uint32_t level(std::int32_t x,
                                                  std::int32_t channel) const noexcept
                {
                    if (row_ == nullptr || x == K_OUTSIDE)
                        return border_;

                    return row_[static_cast<std::ptrdiff_t>(x) * channels_ + channel];
                }

                /// @brief Points to the first byte of the row; null outside the source.
                const std::uint8_t* row_;

                /// @brief Counts the channels of a pixel.
                std::int32_t channels_;

                /// @brief Holds the level of a pixel outside the source.
                std::uint8_t border_;
        };

        /** @brief Stops the process unless the matrix is the scale and translation of the plan. */
        void check_matrix(const AffinePlan& plan) noexcept
        {
            const std::array<float, 6>& m = plan.matrix;

            SA_FATAL_IF(m[1] != 0.0f || m[3] != 0.0f,
                        "apply_affine: the warp turns and shears nothing, but the matrix has the "
                        "off-diagonal terms {} and {}",
                        m[1], m[3]);
            SA_FATAL_IF(!(m[0] > 0.0f) || !(m[4] > 0.0f),
                        "apply_affine: the matrix scales {} and {} must be above zero", m[0], m[4]);
            SA_FATAL_IF(m[0] != plan.scale || m[4] != plan.scale,
                        "apply_affine: the matrix scales {} and {} are not the plan's scale {}",
                        m[0], m[4], plan.scale);
            SA_FATAL_IF(!std::isfinite(m[2]) || !std::isfinite(m[5]),
                        "apply_affine: the matrix needs a finite translation; it has {} and {}",
                        m[2], m[5]);
        }

        /** @brief Returns InvalidDescription unless a size can be that of an image. */
        [[nodiscard]] Status check_size(ImageSize size, const char* role) noexcept
        {
            SA_FAIL_IF(!is_valid_size(size), StatusCode::InvalidDescription,
                       "plan_affine: an {} size of {}x{} must have both sides in [1, {}]", role,
                       size.height, size.width, K_MAX_IMAGE_SIDE);

            return Status();
        }
    } // namespace

    Status validate_affine(const AffineSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.scale >= 0.0f && settings.scale < 1.0f),
                   StatusCode::InvalidDescription,
                   "validate_affine: a scale half-range of {} must be in [0, 1)", settings.scale);
        SA_FAIL_IF(!(settings.translate >= 0.0f && settings.translate <= 0.5f),
                   StatusCode::InvalidDescription,
                   "validate_affine: a translate half-range of {} must be in [0, 0.5]",
                   settings.translate);

        return Status();
    }

    Result<AffinePlan> plan_affine(const AffineSettings& settings, ImageSize source,
                                   ImageSize output, Random& random) noexcept
    {
        SA_TRY(validate_affine(settings));
        SA_TRY(check_size(source, "source"));
        SA_TRY(check_size(output, "output"));

        AffinePlan plan;
        plan.source = source;
        plan.output = output;
        plan.border_value = settings.border_value;
        plan.filter = settings.filter;
        plan.polygon_filter = settings.polygon_filter;

        const float nearest = 0.5f - settings.translate;
        const float farthest = 0.5f + settings.translate;
        plan.scale = random.uniform(1.0f - settings.scale, 1.0f + settings.scale);
        plan.translate_x = random.uniform(nearest, farthest) * static_cast<float>(output.width);
        plan.translate_y = random.uniform(nearest, farthest) * static_cast<float>(output.height);

        const float centre_x = static_cast<float>(source.width) / 2.0f;
        const float centre_y = static_cast<float>(source.height) / 2.0f;
        plan.matrix = {plan.scale, 0.0f, plan.scale * -centre_x + plan.translate_x,
                       0.0f, plan.scale, plan.scale * -centre_y + plan.translate_y};

        return plan;
    }

    void apply_affine(ImageView source, const AffinePlan& plan, Image& destination) noexcept
    {
        check_source(source, destination, "apply_affine");
        SA_FATAL_IF(source.size() != plan.source,
                    "apply_affine: the plan was made for a {}x{} source and this one is {}x{}",
                    plan.source.height, plan.source.width, source.height(), source.width());
        check_matrix(plan);

        destination.reset(plan.output, source.channels());
        const std::vector<Tap> columns =
            make_taps(plan.output.width, source.width(), plan.matrix[0], plan.matrix[2]);
        const std::vector<Tap> rows =
            make_taps(plan.output.height, source.height(), plan.matrix[4], plan.matrix[5]);

        std::uint8_t* out = destination.data();
        for (const Tap& row : rows)
        {
            const RowReader upper(source, row.first, plan.border_value);
            const RowReader lower(source, row.second, plan.border_value);

            for (const Tap& column : columns)
                for (std::int32_t c = 0; c < source.channels(); ++c)
                    *out++ = Detail::blend_rows(upper.blend(column, c), lower.blend(column, c),
                                                row.second_weight);
        }
    }

    Labels apply_affine(const Labels& labels, const AffinePlan& plan) noexcept
    {
        check_matrix(plan);
        const std::array<float, 6>& m = plan.matrix;
        const Detail::OutputFrame frame{plan.output, plan.filter, plan.polygon_filter};

        Labels kept;
        kept.reserve(labels.size());

        for (std::size_t i = 0; i < labels.size(); ++i)
        {
            Detail::WarpedObject object;
            object.class_id = labels.classes()[i];
            object.box = translate_box(scale_box(labels.boxes()[i], m[0], m[4]), m[2], m[5]);
            object.reference = object.box;
            object.outline = labels.outlines()[i];
            map_outline(object.outline, m[0], m[4], m[2], m[5]);
            Detail::add_visible_object(kept, object, frame);
        }

        return kept;
    }
} // namespace SushiAI::Vision::Imaging
