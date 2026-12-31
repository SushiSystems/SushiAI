/**************************************************************************/
/* assignment_rows.hpp                                                    */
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
 * @file assignment_rows.hpp
 * @brief Defines the options, the row arithmetic and the box measures of the assignment kernels.
 * @author Mustafa Garip
 * @see modules/core/device_kernels/README.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/device_math.hpp>

#include <SushiAI/device_kernels/assignment_kernels.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace Detail
        {
            /** @brief Holds the values of a box: x1 y1 x2 y2. */
            inline constexpr std::size_t K_BOX_VALUES = 4;

            /** @brief Holds the distance in pixels by which an anchor must be inside a box. */
            inline constexpr float K_INSIDE_MARGIN = 1e-9f;

            /** @brief Holds the least divisor of an overlap term. */
            inline constexpr float K_OVERLAP_FLOOR = 1e-7f;

            /** @brief Holds 4 / pi^2, which scales a squared angle gap of at most pi / 2 to 1. */
            inline constexpr float K_ANGLE_SCALE = 0.405284734569351f;

            /** @brief Refers to a counter or a maximum that several work-items change at once. */
            using SharedWord = sycl::atomic_ref<std::int32_t, sycl::memory_order::relaxed,
                                                sycl::memory_scope::device,
                                                sycl::access::address_space::global_space>;

            /** @brief Maps the rows of one level's port to anchors and to rows of all levels. */
            struct LevelRows
            {
                std::size_t anchors; /**< Anchors of all levels, A. */
                std::size_t first;   /**< The first anchor of the level. */
                std::size_t cells;   /**< The anchors of the level. */

                /** @brief Returns the image of port row @p i. */
                std::size_t image(std::size_t i) const { return i / cells; }

                /** @brief Returns the anchor of port row @p i. */
                std::size_t anchor(std::size_t i) const { return first + i % cells; }

                /** @brief Returns the row of port row @p i in a `[B * A]` array. */
                std::size_t row(std::size_t i) const { return image(i) * anchors + anchor(i); }
            };

            /** @brief Returns the rows of @p level under @p extents. */
            inline LevelRows rows_of(const AssignmentExtents& extents,
                                     const AssignmentLevel& level) noexcept
            {
                return LevelRows{extents.anchors, level.first, level.anchors};
            }

            /** @brief Holds the extent of a box and a prediction along one axis. */
            struct AxisPair
            {
                float first;  /**< The side of the box. */
                float second; /**< The side of the prediction. */
                float shared; /**< The length both cover, 0 when they are apart. */
                float hull;   /**< The length from the lowest corner to the highest. */
                float shift;  /**< The distance between the two centres. */
            };

            /** @brief Returns the extents of two boxes along @p axis, 0 for x and 1 for y. */
            inline AxisPair measure_axis(const float* box, const float* prediction,
                                         std::size_t axis)
            {
                const float low1 = box[axis];
                const float low2 = prediction[axis];
                const float high1 = box[axis + 2];
                const float high2 = prediction[axis + 2];

                AxisPair pair;
                pair.first = high1 - low1;
                pair.second = high2 - low2;
                pair.shared = std::max(0.0f, std::min(high1, high2) - std::max(low1, low2));
                pair.hull = std::max(high1, high2) - std::min(low1, low2);
                pair.shift = 0.5f * ((low2 + high2) - (low1 + high1));
                return pair;
            }

            /** @brief Returns @p part over @p whole, a @p whole below the floor taken as that. */
            inline float overlap_term(float part, float whole)
            {
                return part / std::max(whole, K_OVERLAP_FLOOR);
            }

            /** @brief Returns the angle whose tangent is @p width over @p height, floored. */
            inline float aspect_angle(float width, float height)
            {
                return SushiBLAS::Math::atan2(width, std::max(height, K_OVERLAP_FLOOR));
            }

            /** @brief Returns the complete IoU of Zheng et al. (2020), a negative one as 0. */
            inline float complete_overlap(const float* box, const float* prediction)
            {
                const AxisPair x = measure_axis(box, prediction, 0);
                const AxisPair y = measure_axis(box, prediction, 1);
                const float shared = x.shared * y.shared;
                const float areas = x.first * y.first + x.second * y.second;
                const float iou = overlap_term(shared, areas - shared);
                const float centre = overlap_term(x.shift * x.shift + y.shift * y.shift,
                                                  x.hull * x.hull + y.hull * y.hull);

                const float gap = aspect_angle(x.second, y.second) - aspect_angle(x.first, y.first);
                const float aspect = K_ANGLE_SCALE * gap * gap;
                const float weight = overlap_term(aspect, (1.0f - iou) + aspect);

                return std::max(0.0f, iou - centre - weight * aspect);
            }

            /**
             * @brief Returns whether the region @p box searches holds the centre of an anchor.
             * @param anchor The K_ANCHOR_VALUES values of the anchor.
             * @param smallest_side The least side of the region in pixels.
             */
            inline bool region_holds(const float* box, float smallest_side, const float* anchor)
            {
                float nearest = K_INSIDE_MARGIN;
                for (std::size_t axis = 0; axis < 2; ++axis)
                {
                    const float centre = 0.5f * (box[axis] + box[axis + 2]);
                    const float half = 0.5f * std::max(box[axis + 2] - box[axis], smallest_side);
                    const float place = anchor[axis] * anchor[2];
                    const float inside = std::min(place - (centre - half), (centre + half) - place);
                    if (!(inside > nearest))
                        return false;
                }
                return true;
            }

            /** @brief Holds what a box and the prediction of an anchor measure together. */
            struct PairMeasure
            {
                bool inside;   /**< Whether the region of the box holds the anchor. */
                float metric;  /**< The alignment metric; 0 outside the region. */
                float overlap; /**< The complete IoU, at least 0; 0 outside the region. */
            };

            /** @brief Measures @p box against the prediction of an anchor scored @p logit. */
            inline PairMeasure measure_pair(const AssignmentRule& rule, const float* box,
                                            const float* anchor, const float* prediction,
                                            float logit)
            {
                if (!region_holds(box, rule.smallest_side, anchor))
                    return PairMeasure{false, 0.0f, 0.0f};

                const float overlap = complete_overlap(box, prediction);
                const float probability = 1.0f / (1.0f + SushiBLAS::Math::exp(-logit));
                const float metric = SushiBLAS::Math::pow(probability, rule.alpha)
                                   * SushiBLAS::Math::pow(overlap, rule.beta);
                return PairMeasure{true, metric, overlap};
            }
        } // namespace Detail
    } // namespace DeviceKernels
} // namespace SushiAI
