/**************************************************************************/
/* assignment_leaf_kernels.cpp                                            */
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
 * @file assignment_leaf_kernels.cpp
 * @brief Implements the kernels that write what the loss reads of an assignment, level by level.
 * @author Mustafa Garip
 * @see modules/core/device_kernels/README.md
 */

#include <SushiAI/device_kernels/assignment_kernels.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/index/index_ops.hpp>

#include "assignment_rows.hpp"
#include "task_options.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            using Detail::K_BOX_VALUES;
            using Detail::LevelRows;
            using Detail::repeatable;
            using SushiBLAS::Dispatch::bind_reads;
            using SushiBLAS::Dispatch::bind_writes;
            using SushiBLAS::Dispatch::read_as;
            using SushiBLAS::Dispatch::write_as;

            /** @brief Writes one class target. */
            struct WriteClassTarget
            {
                LevelRows rows;      /**< Places the leaf among all anchors. */
                std::size_t classes; /**< Classes of a row. */

                /** @brief Writes the score of the anchor at the class of its owner, else 0. */
                void operator()(std::size_t i, const std::int32_t* owners,
                                const std::int32_t* labels, const float* scores,
                                float* leaf) const
                {
                    const std::size_t row = rows.row(i / classes);
                    const std::int32_t slot = owners[row];
                    const bool named = slot != K_NO_BOX
                                    && labels[slot] == static_cast<std::int32_t>(i % classes);
                    leaf[i] = named ? scores[row] : 0.0f;
                }
            };

            /** @brief Writes the weight of an image over the values of its part of a leaf. */
            struct WriteImageWeight
            {
                std::size_t values; /**< The values of one image. */

                /** @brief Writes element @p i. */
                void operator()(std::size_t i, const float* weights, float* leaf) const
                {
                    leaf[i] = weights[i / values];
                }
            };

            /** @brief Writes the box of one anchor and its weight. */
            struct WriteBoxTarget
            {
                LevelRows rows;                /**< Places the leaf among all anchors. */
                std::array<float, 4> safe_box; /**< The box of an anchor with no owner. */

                /** @brief Writes row @p i of the three leaves. */
                void operator()(std::size_t i, const float* anchors, const float* boxes,
                                const std::int32_t* owners, const float* scores,
                                const float* divisor, const float* image_weights, float* mask,
                                float* weight, float* targets) const
                {
                    const std::size_t row = rows.row(i);
                    const std::int32_t slot = owners[row];
                    const bool owned = slot != K_NO_BOX;
                    const float stride = anchors[rows.anchor(i) * K_ANCHOR_VALUES + 2];

                    weight[i] = scores[row] / divisor[0] * image_weights[rows.image(i)];
                    for (std::size_t value = 0; value < K_BOX_VALUES; ++value)
                    {
                        mask[i * K_BOX_VALUES + value] = owned ? 1.0f : 0.0f;
                        targets[i * K_BOX_VALUES + value] =
                            owned ? boxes[static_cast<std::size_t>(slot) * K_BOX_VALUES + value]
                                        / stride
                                  : safe_box[value];
                    }
                }
            };

            /** @brief Returns side @p value of the distances from an anchor to @p box. */
            inline float target_distance(const float* anchor, const float* box, std::size_t value)
            {
                const float place = anchor[value % 2];
                const float corner = box[value] / anchor[2];
                return value < 2 ? place - corner : corner - place;
            }

            /** @brief Writes the distances of one anchor and the scale of their L1 errors. */
            struct WriteDistanceTarget
            {
                LevelRows rows;                  /**< Places the leaf among all anchors. */
                std::array<float, 2> image_size; /**< The width and the height in pixels. */

                /** @brief Writes row @p i of both leaves; an anchor with no owner gets zeros. */
                void operator()(std::size_t i, const float* anchors, const float* boxes,
                                const std::int32_t* owners, const float* weight,
                                float* distances, float* scale) const
                {
                    const std::int32_t slot = owners[rows.row(i)];
                    const float* const anchor = anchors + rows.anchor(i) * K_ANCHOR_VALUES;
                    for (std::size_t value = 0; value < K_BOX_VALUES; ++value)
                    {
                        const std::size_t at = i * K_BOX_VALUES + value;
                        distances[at] = 0.0f;
                        scale[at] = 0.0f;
                        if (slot == K_NO_BOX)
                            continue;

                        distances[at] = target_distance(
                            anchor, boxes + static_cast<std::size_t>(slot) * K_BOX_VALUES, value);
                        scale[at] = anchor[2] / image_size[value % 2]
                                  / static_cast<float>(K_BOX_VALUES) * weight[i];
                    }
                }
            };

            /** @brief Writes the bin weights of one side of one anchor. */
            struct WriteBinWeights
            {
                LevelRows rows;   /**< Places the leaf among all anchors. */
                std::size_t bins; /**< Bins of a side. */
                float margin;     /**< The distance kept below the last bin. */

                /** @brief Writes the bins of side i % 4 of leaf row i / 4. */
                void operator()(std::size_t i, const float* anchors, const float* boxes,
                                const std::int32_t* owners, const float* weight,
                                float* leaf) const
                {
                    float* const side = leaf + i * bins;
                    for (std::size_t bin = 0; bin < bins; ++bin)
                        side[bin] = 0.0f;

                    const std::size_t at = i / K_BOX_VALUES;
                    const std::int32_t slot = owners[rows.row(at)];
                    if (slot == K_NO_BOX)
                        return;

                    const float distance = target_distance(
                        anchors + rows.anchor(at) * K_ANCHOR_VALUES,
                        boxes + static_cast<std::size_t>(slot) * K_BOX_VALUES, i % K_BOX_VALUES);
                    const float ceiling = static_cast<float>(bins - 1) - margin;
                    const float target = std::min(std::max(distance, 0.0f), ceiling);
                    const std::size_t below = static_cast<std::size_t>(target);
                    const float above = target - static_cast<float>(below);
                    const float share = weight[at] / static_cast<float>(K_BOX_VALUES);
                    side[below] = (1.0f - above) * share;
                    side[below + 1] = above * share;
                }
            };
        } // namespace

        void record_class_leaf(SushiBLAS::TaskRecorder& recorder,
                               const AssignmentExtents& extents, const AssignmentLevel& level,
                               const AssignmentState& state, SushiBLAS::Tensor& target_scores)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                extents.images * level.anchors * extents.classes,
                bind_writes(bind_reads(WriteClassTarget{Detail::rows_of(extents, level),
                                                        extents.classes},
                                       read_as<std::int32_t>(state.owners),
                                       read_as<std::int32_t>(state.labels),
                                       read_as<float>(state.scores)),
                            write_as<float>(target_scores)),
                repeatable("sushiai.assignment.class_leaf"));
        }

        void record_image_weight_leaf(SushiBLAS::TaskRecorder& recorder,
                                      const AssignmentExtents& extents,
                                      const AssignmentLevel& level,
                                      const SushiBLAS::Tensor& image_weights,
                                      SushiBLAS::Tensor& score_weights)
        {
            const std::size_t values = level.anchors * extents.classes;
            SushiBLAS::IndexOps index(recorder);
            index.for_each(extents.images * values,
                           bind_writes(bind_reads(WriteImageWeight{values},
                                                  read_as<float>(image_weights)),
                                       write_as<float>(score_weights)),
                           repeatable("sushiai.assignment.image_weight_leaf"));
        }

        void record_box_leaves(SushiBLAS::TaskRecorder& recorder,
                               const AssignmentExtents& extents, const AssignmentLevel& level,
                               const std::array<float, 4>& safe_box, const AssignmentState& state,
                               const SushiBLAS::Tensor& divisor,
                               const SushiBLAS::Tensor& image_weights,
                               SushiBLAS::Tensor& box_mask, SushiBLAS::Tensor& normalized_weight,
                               SushiBLAS::Tensor& target_boxes)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                extents.images * level.anchors,
                bind_writes(bind_reads(WriteBoxTarget{Detail::rows_of(extents, level), safe_box},
                                       read_as<float>(state.anchors), read_as<float>(state.boxes),
                                       read_as<std::int32_t>(state.owners),
                                       read_as<float>(state.scores), read_as<float>(divisor),
                                       read_as<float>(image_weights)),
                            write_as<float>(box_mask), write_as<float>(normalized_weight),
                            write_as<float>(target_boxes)),
                repeatable("sushiai.assignment.box_leaves"));
        }

        void record_distance_leaves(SushiBLAS::TaskRecorder& recorder,
                                    const AssignmentExtents& extents,
                                    const AssignmentLevel& level,
                                    const std::array<float, 2>& image_size,
                                    const AssignmentState& state,
                                    const SushiBLAS::Tensor& normalized_weight,
                                    SushiBLAS::Tensor& target_distances,
                                    SushiBLAS::Tensor& l1_scale)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                extents.images * level.anchors,
                bind_writes(
                    bind_reads(WriteDistanceTarget{Detail::rows_of(extents, level), image_size},
                               read_as<float>(state.anchors), read_as<float>(state.boxes),
                               read_as<std::int32_t>(state.owners),
                               read_as<float>(normalized_weight)),
                    write_as<float>(target_distances), write_as<float>(l1_scale)),
                repeatable("sushiai.assignment.distance_leaves"));
        }

        void record_distribution_leaf(SushiBLAS::TaskRecorder& recorder,
                                      const AssignmentExtents& extents,
                                      const AssignmentLevel& level, float margin,
                                      const AssignmentState& state,
                                      const SushiBLAS::Tensor& normalized_weight,
                                      SushiBLAS::Tensor& distribution_weights)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                extents.images * level.anchors * K_BOX_VALUES,
                bind_writes(bind_reads(WriteBinWeights{Detail::rows_of(extents, level),
                                                       extents.bins, margin},
                                       read_as<float>(state.anchors), read_as<float>(state.boxes),
                                       read_as<std::int32_t>(state.owners),
                                       read_as<float>(normalized_weight)),
                            write_as<float>(distribution_weights)),
                repeatable("sushiai.assignment.distribution_leaf"));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
