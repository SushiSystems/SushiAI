/**************************************************************************/
/* assignment_kernels.hpp                                                 */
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
 * @file assignment_kernels.hpp
 * @brief Declares the kernels that give the anchors of a detection head their ground-truth boxes.
 * @author Mustafa Garip
 * @see modules/core/device_kernels/README.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/device_kernels/export.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        /** @brief Holds the owner of an anchor no box holds, and the label of an empty box slot. */
        inline constexpr std::int32_t K_NO_BOX = -1;

        /** @brief Holds the values of one row of AssignmentState::anchors: x, y and the stride. */
        inline constexpr std::size_t K_ANCHOR_VALUES = 3;

        /** @brief Holds the values of one row of AssignmentState::largest: metric, then overlap. */
        inline constexpr std::size_t K_LARGEST_VALUES = 2;

        /** @brief Holds the extents every kernel of one assignment shares. */
        struct AssignmentExtents
        {
            std::size_t images;  /**< Images of the batch, B. */
            std::size_t anchors; /**< Anchors of all levels, A. */
            std::size_t classes; /**< Classes, C. */
            std::size_t bins;    /**< Distribution bins of a box side; 1 for a plain distance. */
            std::size_t boxes;   /**< Box slots of an image, M. */
        };

        /** @brief Places one level among the anchors of all levels. */
        struct AssignmentLevel
        {
            std::size_t first;   /**< The index of its first anchor. */
            std::size_t anchors; /**< Its cells, in row-major order. */
        };

        /** @brief Holds how a box and a prediction are measured against each other. */
        struct AssignmentRule
        {
            float alpha;         /**< The exponent of the class probability. */
            float beta;          /**< The exponent of the overlap. */
            float smallest_side; /**< The least side, in pixels, of the region a box searches. */
            float epsilon;       /**< The term added to the divisor of a score. */
        };

        /** @brief Holds how one ranking of the candidates is cut into lists. */
        struct CandidateLists
        {
            std::size_t kept;  /**< The candidates a box keeps, K. */
            std::size_t slice; /**< The most anchors one list is ranked from. */
            std::size_t lists; /**< The lists of one box over all levels, S. */
        };

        /** @brief Names the tensors the kernels of one assignment hand to each other. */
        struct AssignmentState
        {
            const SushiBLAS::Tensor& anchors; /**< `[A, 3]` centre in grid units, stride. */
            const SushiBLAS::Tensor& boxes;   /**< `[B * M, 4]` x1 y1 x2 y2 in pixels. */
            const SushiBLAS::Tensor& labels;  /**< `[B * M]` INT32 classes, or K_NO_BOX. */
            SushiBLAS::Tensor& predicted;     /**< `[B * A, 4]` x1 y1 x2 y2 in pixels. */
            SushiBLAS::Tensor& owners;        /**< `[B * A]` INT32 box slots, or K_NO_BOX. */
            SushiBLAS::Tensor& holders;       /**< `[B * A]` INT32 boxes that picked the anchor. */
            SushiBLAS::Tensor& list_metrics;  /**< `[B * M, S, K]` metrics, largest first. */
            SushiBLAS::Tensor& list_anchors;  /**< `[B * M, S, K]` INT32 anchors of the metrics. */
            SushiBLAS::Tensor& pick_metrics;  /**< `[B * M, K]` metrics, largest first. */
            SushiBLAS::Tensor& pick_anchors;  /**< `[B * M, K]` INT32 anchors of the metrics. */
            SushiBLAS::Tensor& metrics;       /**< `[B * A]` metric of an anchor and its owner. */
            SushiBLAS::Tensor& largest;       /**< `[B * M, 2]` INT32 bits of a box's maxima. */
            SushiBLAS::Tensor& scores;        /**< `[B * A]` soft class target of an anchor. */
        };

        /**
         * @brief Decodes the predictions of @p level, frees its anchors and looks for a
         *        prediction that is not finite.
         * @param first_bad `[2]` INT32; the box and the score part take the smallest index of a
         *        value that is not finite, if it is below what they hold.
         */
        SA_DEVICE_API void record_prediction_decode(SushiBLAS::TaskRecorder& recorder,
                                                    const AssignmentExtents& extents,
                                                    const AssignmentLevel& level,
                                                    const SushiBLAS::Tensor& box_port,
                                                    const SushiBLAS::Tensor& score_port,
                                                    const AssignmentState& state,
                                                    SushiBLAS::Tensor& first_bad);

        /**
         * @brief Ranks the anchors of @p level for every box, one list per slice of the level.
         * @param first_list The index of the level's first list among those of a box.
         * @param settled Ranks the anchors a box owns, not those its region contains.
         */
        SA_DEVICE_API void record_candidate_lists(SushiBLAS::TaskRecorder& recorder,
                                                  const AssignmentExtents& extents,
                                                  const AssignmentLevel& level,
                                                  const AssignmentRule& rule,
                                                  const CandidateLists& cut,
                                                  std::size_t first_list, bool settled,
                                                  const SushiBLAS::Tensor& score_port,
                                                  const AssignmentState& state);

        /** @brief Merges the lists of each box and enters its picks in the holders and owners. */
        SA_DEVICE_API void record_candidate_picks(SushiBLAS::TaskRecorder& recorder,
                                                  const AssignmentExtents& extents,
                                                  const CandidateLists& cut,
                                                  const AssignmentState& state);

        /**
         * @brief Leaves each anchor one owner or none: of several boxes that picked it, the box
         *        of its image with the largest overlap. Clears the holders.
         */
        SA_DEVICE_API void record_contest_settling(SushiBLAS::TaskRecorder& recorder,
                                                   const AssignmentExtents& extents,
                                                   const AssignmentRule& rule,
                                                   const AssignmentState& state);

        /** @brief Measures each owned anchor of @p level and raises the maxima of its owner. */
        SA_DEVICE_API void record_owner_metrics(SushiBLAS::TaskRecorder& recorder,
                                                const AssignmentExtents& extents,
                                                const AssignmentLevel& level,
                                                const AssignmentRule& rule,
                                                const SushiBLAS::Tensor& score_port,
                                                const AssignmentState& state);

        /** @brief Writes the soft class target of every anchor from the maxima of its owner. */
        SA_DEVICE_API void record_target_scores(SushiBLAS::TaskRecorder& recorder,
                                                const AssignmentExtents& extents,
                                                const AssignmentRule& rule,
                                                const AssignmentState& state);

        /** @brief Writes @p total, or @p least when it is larger, into the `[1]` @p divisor. */
        SA_DEVICE_API void record_score_divisor(SushiBLAS::TaskRecorder& recorder,
                                                const SushiBLAS::Tensor& total, float least,
                                                SushiBLAS::Tensor& divisor);

        /** @brief Writes the `[B, H, W, C]` soft class targets of @p level. */
        SA_DEVICE_API void record_class_leaf(SushiBLAS::TaskRecorder& recorder,
                                             const AssignmentExtents& extents,
                                             const AssignmentLevel& level,
                                             const AssignmentState& state,
                                             SushiBLAS::Tensor& target_scores);

        /** @brief Writes the weight of its image over each value of the `[B, H, W, C]` leaf. */
        SA_DEVICE_API void record_image_weight_leaf(SushiBLAS::TaskRecorder& recorder,
                                                    const AssignmentExtents& extents,
                                                    const AssignmentLevel& level,
                                                    const SushiBLAS::Tensor& image_weights,
                                                    SushiBLAS::Tensor& score_weights);

        /**
         * @brief Writes the box mask, the normalized weight and the target box of @p level.
         * @param image_weights `[B]` factors of the weights.
         * @param safe_box The box, in grid units, of an anchor with no owner.
         */
        SA_DEVICE_API void record_box_leaves(SushiBLAS::TaskRecorder& recorder,
                                             const AssignmentExtents& extents,
                                             const AssignmentLevel& level,
                                             const std::array<float, 4>& safe_box,
                                             const AssignmentState& state,
                                             const SushiBLAS::Tensor& divisor,
                                             const SushiBLAS::Tensor& image_weights,
                                             SushiBLAS::Tensor& box_mask,
                                             SushiBLAS::Tensor& normalized_weight,
                                             SushiBLAS::Tensor& target_boxes);

        /**
         * @brief Writes the target distances of @p level and the scale of each L1 error.
         * @param image_size The width and the height of the network input in pixels.
         */
        SA_DEVICE_API void record_distance_leaves(SushiBLAS::TaskRecorder& recorder,
                                                  const AssignmentExtents& extents,
                                                  const AssignmentLevel& level,
                                                  const std::array<float, 2>& image_size,
                                                  const AssignmentState& state,
                                                  const SushiBLAS::Tensor& normalized_weight,
                                                  SushiBLAS::Tensor& target_distances,
                                                  SushiBLAS::Tensor& l1_scale);

        /**
         * @brief Writes the `[B, H, W, 4 * bins]` weights of the two bins around each distance.
         * @param margin The distance kept between a target and the last bin.
         * @pre The extents hold at least 2 bins.
         */
        SA_DEVICE_API void record_distribution_leaf(SushiBLAS::TaskRecorder& recorder,
                                                    const AssignmentExtents& extents,
                                                    const AssignmentLevel& level, float margin,
                                                    const AssignmentState& state,
                                                    const SushiBLAS::Tensor& normalized_weight,
                                                    SushiBLAS::Tensor& distribution_weights);
    } // namespace DeviceKernels
} // namespace SushiAI
