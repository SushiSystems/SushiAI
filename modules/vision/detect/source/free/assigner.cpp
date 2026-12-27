/**************************************************************************/
/* assigner.cpp                                                           */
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
 * @file assigner.cpp
 * @brief Implements the assignment of ground-truth boxes to anchors by task alignment.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/free/assigner.md
 */

#include <SushiAI/vision/detect/free/assigner.hpp>

#include <algorithm>
#include <cmath>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/free/anchors.hpp>
#include <SushiAI/vision/detect/iou.hpp>
#include <SushiAI/vision/detect/top_k.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Free
    {
        namespace
        {
            /** @brief Holds the distance in pixels by which an anchor must be inside a box. */
            constexpr float K_INSIDE_MARGIN = 1e-9f;

            /** @brief Holds the region whose anchors a ground-truth box may take. */
            class SearchRegion final
            {
                public:
                    /** @brief Covers @p truth, widened about its centre to @p smallest_side. */
                    SearchRegion(SushiRuntime::span<const float> truth,
                                 float smallest_side) noexcept
                    {
                        float centred[K_BOX_VALUES];
                        xyxy_to_xywh(truth, centred);
                        centred[2] = std::max(centred[2], smallest_side);
                        centred[3] = std::max(centred[3], smallest_side);
                        xywh_to_xyxy(centred, corners_);
                    }

                    /** @brief Returns whether the point @p x, @p y is inside, off the border. */
                    [[nodiscard]] bool contains(float x, float y) const noexcept
                    {
                        const float across = std::min(x - corners_[0], corners_[2] - x);
                        const float down = std::min(y - corners_[1], corners_[3] - y);
                        return std::min(across, down) > K_INSIDE_MARGIN;
                    }

                private:
                    float corners_[K_BOX_VALUES]; /**< x1 y1 x2 y2 in pixels. */
            };

            /** @brief Returns InvalidDescription unless @p inputs hold what their extents say. */
            [[nodiscard]] Status check_arrays(const AssignerInputs& inputs,
                                              std::int64_t num_classes) noexcept
            {
                SA_FAIL_IF(inputs.batch < 1 || inputs.anchors < 1 || inputs.max_boxes < 0,
                           StatusCode::InvalidDescription,
                           "an assigner takes a positive batch and anchor count and no negative "
                           "box count; got {}, {} and {}",
                           inputs.batch, inputs.anchors, inputs.max_boxes);

                const std::size_t anchors = static_cast<std::size_t>(inputs.anchors);
                const std::size_t rows = static_cast<std::size_t>(inputs.batch) * anchors;
                SA_FAIL_IF(inputs.scores.size() != rows * static_cast<std::size_t>(num_classes)
                               || inputs.boxes.size() != rows * K_BOX_VALUES
                               || inputs.anchor_points.size() != anchors * K_POINT_VALUES,
                           StatusCode::InvalidDescription,
                           "predictions of [{}, {}] anchors and {} classes do not fit {} scores, "
                           "{} box values and {} point values",
                           inputs.batch, inputs.anchors, num_classes, inputs.scores.size(),
                           inputs.boxes.size(), inputs.anchor_points.size());

                const std::size_t truths =
                    static_cast<std::size_t>(inputs.batch * inputs.max_boxes);
                SA_FAIL_IF(inputs.gt_labels.size() != truths
                               || inputs.gt_boxes.size() != truths * K_BOX_VALUES
                               || inputs.gt_valid.size() != truths,
                           StatusCode::InvalidDescription,
                           "ground truth of [{}, {}] boxes does not fit {} labels, {} box values "
                           "and {} flags",
                           inputs.batch, inputs.max_boxes, inputs.gt_labels.size(),
                           inputs.gt_boxes.size(), inputs.gt_valid.size());
                return Status();
            }

            /** @brief Sizes @p assignment for @p inputs, with no anchor assigned. */
            void clear_assignment(const AssignerInputs& inputs, std::int64_t num_classes,
                                  Assignment& assignment)
            {
                const std::size_t rows = static_cast<std::size_t>(inputs.batch * inputs.anchors);
                assignment.batch = inputs.batch;
                assignment.anchors = inputs.anchors;
                assignment.num_classes = num_classes;
                assignment.foreground_mask.assign(rows, 0);
                assignment.target_boxes.assign(rows * K_BOX_VALUES, 0.0f);
                assignment.target_scores.assign(rows * static_cast<std::size_t>(num_classes),
                                                0.0f);
                assignment.target_labels.assign(rows, num_classes);
                assignment.target_indices.assign(rows, 0);
            }
        } // namespace

        /** @brief Holds the rows of one image of an assigner call. */
        struct TaskAlignedAssigner::ImageView
        {
            /** @brief Points at the rows of image @p image of @p inputs. */
            ImageView(const AssignerInputs& inputs, std::size_t image,
                      std::size_t num_classes) noexcept
                : anchors(static_cast<std::size_t>(inputs.anchors)),
                  boxes(static_cast<std::size_t>(inputs.max_boxes)), classes(num_classes),
                  first_row(image * anchors), points(inputs.anchor_points.data()),
                  scores(inputs.scores.data() + first_row * classes),
                  predictions(inputs.boxes.data() + first_row * K_BOX_VALUES),
                  labels(inputs.gt_labels.data() + image * boxes),
                  truths(inputs.gt_boxes.data() + image * boxes * K_BOX_VALUES),
                  valid(inputs.gt_valid.data() + image * boxes)
            {

            }

            /** @brief Returns the four values of ground-truth box @p box. */
            [[nodiscard]] SushiRuntime::span<const float> truth(std::size_t box) const noexcept
            {
                return {truths + box * K_BOX_VALUES, K_BOX_VALUES};
            }

            /** @brief Returns the four values the prediction of @p anchor holds. */
            [[nodiscard]] SushiRuntime::span<const float> prediction(
                std::size_t anchor) const noexcept
            {
                return {predictions + anchor * K_BOX_VALUES, K_BOX_VALUES};
            }

            std::size_t anchors;        /**< Anchors, A. */
            std::size_t boxes;          /**< Ground-truth rows, M. */
            std::size_t classes;        /**< Classes, C. */
            std::size_t first_row;      /**< The image's first row in a `[B, A]` array. */
            const float* points;        /**< `[A, 2]`. */
            const float* scores;        /**< `[A, C]`. */
            const float* predictions;   /**< `[A, 4]`. */
            const std::int64_t* labels; /**< `[M]`. */
            const float* truths;        /**< `[M, 4]`. */
            const std::uint8_t* valid;  /**< `[M]`. */
        };

        TaskAlignedAssigner::TaskAlignedAssigner(const AssignerConfig& config) noexcept
            : config_(config)
        {

        }

        Result<TaskAlignedAssigner> TaskAlignedAssigner::make(const AssignerConfig& config) noexcept
        {
            SA_FAIL_IF(config.topk < 1 || config.topk2 < 1 || config.num_classes < 1,
                       StatusCode::InvalidDescription,
                       "an assigner takes a positive topk, topk2 and class count; got {}, {} "
                       "and {}",
                       config.topk, config.topk2, config.num_classes);
            SA_FAIL_IF(!(config.stride_val >= 0.0f) || !(config.eps >= 0.0f),
                       StatusCode::InvalidDescription,
                       "an assigner takes a stride_val and an eps of at least 0; got {} and {}",
                       config.stride_val, config.eps);
            return TaskAlignedAssigner(config);
        }

        Status TaskAlignedAssigner::check_inputs(const AssignerInputs& inputs) const noexcept
        {
            SA_TRY(check_arrays(inputs, config_.num_classes));
            SA_FAIL_IF(inputs.anchors < std::max(config_.topk, config_.topk2),
                       StatusCode::InvalidDescription,
                       "{} anchors cannot fill a selection of topk {} and topk2 {}",
                       inputs.anchors, config_.topk, config_.topk2);

            for (std::size_t row = 0; row < inputs.gt_labels.size(); ++row)
            {
                const std::int64_t label = inputs.gt_labels[row];
                SA_FAIL_IF(inputs.gt_valid[row] != 0
                               && (label < 0 || label >= config_.num_classes),
                           StatusCode::InvalidDescription,
                           "ground-truth row {} of the batch has class {} of {}", row, label,
                           config_.num_classes);
            }
            return Status();
        }

        void TaskAlignedAssigner::measure_image(const ImageView& image)
        {
            const std::size_t pairs = image.boxes * image.anchors;
            metrics_.assign(pairs, 0.0f);
            overlaps_.assign(pairs, 0.0f);
            holds_.assign(pairs, 0);

            for (std::size_t box = 0; box < image.boxes; ++box)
            {
                if (image.valid[box] == 0)
                    continue;

                const SearchRegion region(image.truth(box), config_.stride_val);
                const std::size_t label = static_cast<std::size_t>(image.labels[box]);
                for (std::size_t anchor = 0; anchor < image.anchors; ++anchor)
                {
                    const float* const point = image.points + anchor * K_POINT_VALUES;
                    if (!region.contains(point[0], point[1]))
                        continue;

                    const float score = image.scores[anchor * image.classes + label];
                    const float overlap =
                        std::max(0.0f, complete_iou(image.truth(box), image.prediction(anchor)));
                    const std::size_t pair = box * image.anchors + anchor;
                    holds_[pair] = 1;
                    overlaps_[pair] = overlap;
                    metrics_[pair] =
                        std::pow(score, config_.alpha) * std::pow(overlap, config_.beta);
                }
            }
        }

        void TaskAlignedAssigner::keep_best(const ImageView& image, std::int64_t count)
        {
            for (std::size_t box = 0; box < image.boxes; ++box)
            {
                if (image.valid[box] == 0)
                    continue;

                std::uint8_t* const held = holds_.data() + box * image.anchors;
                const float* const metrics = metrics_.data() + box * image.anchors;
                ranked_.resize(image.anchors);
                for (std::size_t anchor = 0; anchor < image.anchors; ++anchor)
                    ranked_[anchor] = held[anchor] != 0 ? metrics[anchor] : 0.0f;
                select_top_k(ranked_, count, best_);

                // A place no held anchor fills goes to one the box does not hold, and is lost.
                kept_.assign(image.anchors, 0);
                for (const std::int64_t anchor : best_)
                    kept_[static_cast<std::size_t>(anchor)] = held[anchor];
                std::copy(kept_.begin(), kept_.end(), held);
            }
        }

        void TaskAlignedAssigner::settle_contests(const ImageView& image)
        {
            holders_.assign(image.anchors, 0);
            for (std::size_t box = 0; box < image.boxes; ++box)
                for (std::size_t anchor = 0; anchor < image.anchors; ++anchor)
                    holders_[anchor] += holds_[box * image.anchors + anchor];

            for (std::size_t anchor = 0; anchor < image.anchors; ++anchor)
            {
                if (holders_[anchor] < 2)
                    continue;

                std::size_t winner = 0;
                float largest = -1.0f;
                for (std::size_t box = 0; box < image.boxes; ++box)
                {
                    const std::size_t pair = box * image.anchors + anchor;
                    holds_[pair] = 0;
                    if (image.valid[box] != 0 && overlaps_[pair] > largest)
                    {
                        winner = box;
                        largest = overlaps_[pair];
                    }
                }
                holds_[winner * image.anchors + anchor] = 1;
            }
        }

        void TaskAlignedAssigner::write_targets(const ImageView& image,
                                                Assignment& assignment) const
        {
            // An anchor no box holds carries the label and the box of row 0, at a score of 0.
            for (std::size_t anchor = 0; anchor < image.anchors; ++anchor)
                write_owner(image, 0, anchor, assignment);

            for (std::size_t box = 0; box < image.boxes; ++box)
            {
                const std::size_t first = box * image.anchors;
                float largest_metric = 0.0f;
                float largest_overlap = 0.0f;
                for (std::size_t anchor = 0; anchor < image.anchors; ++anchor)
                {
                    if (holds_[first + anchor] == 0)
                        continue;

                    largest_metric = std::max(largest_metric, metrics_[first + anchor]);
                    largest_overlap = std::max(largest_overlap, overlaps_[first + anchor]);
                }

                for (std::size_t anchor = 0; anchor < image.anchors; ++anchor)
                {
                    if (holds_[first + anchor] == 0)
                        continue;

                    const std::size_t row = image.first_row + anchor;
                    const std::size_t label = static_cast<std::size_t>(image.labels[box]);
                    write_owner(image, box, anchor, assignment);
                    assignment.foreground_mask[row] = 1;
                    assignment.target_scores[row * image.classes + label] =
                        metrics_[first + anchor] * largest_overlap
                        / (largest_metric + config_.eps);
                }
            }
        }

        void TaskAlignedAssigner::write_owner(const ImageView& image, std::size_t box,
                                              std::size_t anchor, Assignment& assignment) noexcept
        {
            const std::size_t row = image.first_row + anchor;
            assignment.target_labels[row] = image.labels[box];
            assignment.target_indices[row] = static_cast<std::int64_t>(box);
            std::copy_n(image.truth(box).data(), K_BOX_VALUES,
                        assignment.target_boxes.data() + row * K_BOX_VALUES);
        }

        Status TaskAlignedAssigner::assign(const AssignerInputs& inputs,
                                           Assignment& assignment) noexcept
        {
            SA_TRY(check_inputs(inputs));
            clear_assignment(inputs, config_.num_classes, assignment);
            if (inputs.max_boxes == 0)
                return Status();

            for (std::size_t index = 0; index < static_cast<std::size_t>(inputs.batch); ++index)
            {
                const ImageView image(inputs, index,
                                      static_cast<std::size_t>(config_.num_classes));
                measure_image(image);
                keep_best(image, config_.topk);
                settle_contests(image);
                if (config_.topk2 != config_.topk)
                    keep_best(image, config_.topk2);
                write_targets(image, assignment);
            }
            return Status();
        }

    } // namespace Vision::Detect::Free
} // namespace SushiAI
