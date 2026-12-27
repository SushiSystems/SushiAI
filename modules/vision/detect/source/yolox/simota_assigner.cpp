/**************************************************************************/
/* simota_assigner.cpp                                                    */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/* Adapted from YOLOX 0.3.0, yolox/models/yolo_head.py:                   */
/* Copyright (c) Megvii Inc. All rights reserved.                         */
/* YOLOX is licensed under the Apache License, Version 2.0.               */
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
 * @file simota_assigner.cpp
 * @brief Implements SimOTAAssigner in the order of YOLOX 0.3.0's get_assignments().
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/yolox/simota_assigner.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        namespace
        {
            /** @brief Holds the cost a candidate outside a truth's box or centre pays. */
            constexpr float K_OUTSIDE_PENALTY = 100000.0f;

            /** @brief Holds the epsilon of -log(IoU). */
            constexpr float K_IOU_EPSILON = 1e-8f;

            /** @brief Holds the floor torch's binary cross entropy clamps its logarithms to. */
            constexpr float K_LOG_FLOOR = -100.0f;

            /** @brief Returns log(@p value) clamped to K_LOG_FLOOR. */
            [[nodiscard]] float clamped_log(float value) noexcept
            {
                return value > 0.0f ? std::max(std::log(value), K_LOG_FLOOR) : K_LOG_FLOOR;
            }

            /** @brief Returns log(1 - @p value) clamped to K_LOG_FLOOR. */
            [[nodiscard]] float clamped_log_complement(float value) noexcept
            {
                return value < 1.0f ? std::max(std::log1p(-value), K_LOG_FLOOR) : K_LOG_FLOOR;
            }

            /**
             * @brief Returns the IoU of a predicted box, centre and size, and a truth box,
             *        x1 y1 x2 y2; 0 when they do not overlap.
             */
            [[nodiscard]] float overlap(const float* predicted, const float* truth) noexcept
            {
                const float left =
                    std::max(predicted[0] - predicted[2] * 0.5f, truth[0]);
                const float top = std::max(predicted[1] - predicted[3] * 0.5f, truth[1]);
                const float right = std::min(predicted[0] + predicted[2] * 0.5f, truth[2]);
                const float bottom = std::min(predicted[1] + predicted[3] * 0.5f, truth[3]);
                if (!(left < right) || !(top < bottom))
                    return 0.0f;

                const float inter = (right - left) * (bottom - top);
                const float area = (truth[2] - truth[0]) * (truth[3] - truth[1])
                                 + predicted[2] * predicted[3];
                return inter / (area - inter);
            }

            /** @brief Reports whether (@p x, @p y) lies strictly inside x1 y1 x2 y2 @p box. */
            [[nodiscard]] bool lies_inside(float x, float y, float x1, float y1, float x2,
                                           float y2) noexcept
            {
                return x - x1 > 0.0f && y - y1 > 0.0f && x2 - x > 0.0f && y2 - y > 0.0f;
            }

            /** @brief Returns InvalidDescription unless every array of @p inputs fits its shape. */
            [[nodiscard]] Status check_inputs(const SimOTAInputs& inputs)
            {
                SA_FAIL_IF(inputs.batch < 1 || inputs.anchors < 1 || inputs.classes < 1
                               || inputs.max_boxes < 0,
                           StatusCode::InvalidDescription,
                           "SimOTA needs a positive batch, cell and class count; got {} images, "
                           "{} cells, {} classes and {} truth rows",
                           inputs.batch, inputs.anchors, inputs.classes, inputs.max_boxes);

                const std::size_t rows = static_cast<std::size_t>(inputs.batch * inputs.anchors);
                const std::size_t anchors = static_cast<std::size_t>(inputs.anchors);
                const std::size_t truths =
                    static_cast<std::size_t>(inputs.batch * inputs.max_boxes);
                SA_FAIL_IF(
                    inputs.scores.size() != rows * static_cast<std::size_t>(inputs.classes)
                        || inputs.boxes.size() != rows * K_BOX_VALUES
                        || inputs.centres.size() != anchors * 2
                        || inputs.strides.size() != anchors,
                    StatusCode::InvalidDescription,
                    "SimOTA of {} images of {} cells holds {} scores, {} box values, {} centre "
                    "values and {} strides",
                    inputs.batch, inputs.anchors, inputs.scores.size(), inputs.boxes.size(),
                    inputs.centres.size(), inputs.strides.size());
                SA_FAIL_IF(inputs.gt_labels.size() != truths
                               || inputs.gt_boxes.size() != truths * K_BOX_VALUES
                               || inputs.gt_valid.size() != truths,
                           StatusCode::InvalidDescription,
                           "SimOTA of {} images of {} truth rows holds {} labels, {} box values "
                           "and {} flags",
                           inputs.batch, inputs.max_boxes, inputs.gt_labels.size(),
                           inputs.gt_boxes.size(), inputs.gt_valid.size());

                for (std::size_t row = 0; row < truths; ++row)
                {
                    if (inputs.gt_valid[row] == 0)
                        continue;
                    SA_FAIL_IF(inputs.gt_labels[row] < 0 || inputs.gt_labels[row] >= inputs.classes,
                               StatusCode::InvalidDescription,
                               "truth row {} has the label {}; SimOTA holds {} classes", row,
                               inputs.gt_labels[row], inputs.classes);
                }
                return Status();
            }

            /** @brief Sizes @p assignment to @p inputs with every cell off the foreground. */
            void clear(const SimOTAInputs& inputs, Assignment& assignment)
            {
                const std::size_t rows = static_cast<std::size_t>(inputs.batch * inputs.anchors);
                assignment.batch = inputs.batch;
                assignment.anchors = inputs.anchors;
                assignment.num_classes = inputs.classes;
                assignment.foreground_mask.assign(rows, 0);
                assignment.target_boxes.assign(rows * K_BOX_VALUES, 0.0f);
                assignment.target_scores.assign(
                    rows * static_cast<std::size_t>(inputs.classes), 0.0f);
                assignment.target_labels.assign(rows, 0);
                assignment.target_indices.assign(rows, 0);
            }
        } // namespace

        Result<SimOTAAssigner> SimOTAAssigner::make(const SimOTAConfig& config) noexcept
        {
            SA_TRY(validate_simota_config(config, "SimOTA"));
            return Result<SimOTAAssigner>(SimOTAAssigner(config));
        }

        SimOTAAssigner::SimOTAAssigner(const SimOTAConfig& config) noexcept : config_(config)
        {

        }

        Status SimOTAAssigner::assign(const SimOTAInputs& inputs, Assignment& assignment) noexcept
        {
            SA_TRY(check_inputs(inputs));
            clear(inputs, assignment);

            for (std::size_t image = 0; image < static_cast<std::size_t>(inputs.batch); ++image)
            {
                find_candidates(inputs, image);
                if (truths_.empty() || candidates_.empty())
                    continue;

                price_candidates(inputs, image);
                match_cheapest();
                resolve_conflicts();
                write_targets(inputs, image, assignment);
            }

            return Status();
        }

        void SimOTAAssigner::find_candidates(const SimOTAInputs& inputs, std::size_t image)
        {
            const std::size_t max_boxes = static_cast<std::size_t>(inputs.max_boxes);
            truths_.clear();
            for (std::size_t row = 0; row < max_boxes; ++row)
            {
                if (inputs.gt_valid[image * max_boxes + row] != 0)
                    truths_.push_back(static_cast<std::int64_t>(row));
            }

            candidates_.clear();
            central_.clear();
            const std::size_t count = truths_.size();
            for (std::int64_t anchor = 0; anchor < inputs.anchors; ++anchor)
            {
                const std::size_t a = static_cast<std::size_t>(anchor);
                const float x = inputs.centres[a * 2];
                const float y = inputs.centres[a * 2 + 1];
                const float reach = config_.center_radius * inputs.strides[a];
                bool candidate = false;
                const std::size_t held = central_.size();
                central_.resize(held + count, 0);

                for (std::size_t truth = 0; truth < count; ++truth)
                {
                    const float* const box = inputs.gt_boxes.data()
                        + (image * max_boxes + static_cast<std::size_t>(truths_[truth]))
                              * K_BOX_VALUES;
                    const float middle_x = (box[0] + box[2]) * 0.5f;
                    const float middle_y = (box[1] + box[3]) * 0.5f;
                    const bool in_box = lies_inside(x, y, box[0], box[1], box[2], box[3]);
                    const bool in_centre =
                        lies_inside(x, y, middle_x - reach, middle_y - reach, middle_x + reach,
                                    middle_y + reach);
                    candidate = candidate || in_box || in_centre;
                    central_[held + truth] = in_box && in_centre ? 1 : 0;
                }

                if (candidate)
                    candidates_.push_back(anchor);
                else
                    central_.resize(held);
            }
        }

        void SimOTAAssigner::price_candidates(const SimOTAInputs& inputs, std::size_t image)
        {
            const std::size_t max_boxes = static_cast<std::size_t>(inputs.max_boxes);
            const std::size_t classes = static_cast<std::size_t>(inputs.classes);
            const std::size_t count = truths_.size();
            ious_.assign(candidates_.size() * count, 0.0f);
            costs_.assign(candidates_.size() * count, 0.0f);

            for (std::size_t k = 0; k < candidates_.size(); ++k)
            {
                const std::size_t row = image * static_cast<std::size_t>(inputs.anchors)
                                      + static_cast<std::size_t>(candidates_[k]);
                const float* const scores = inputs.scores.data() + row * classes;
                const float* const predicted = inputs.boxes.data() + row * K_BOX_VALUES;

                // The cross entropy of every class against 0; a truth swaps its own class to 1.
                float background = 0.0f;
                for (std::size_t at = 0; at < classes; ++at)
                    background -= clamped_log_complement(std::sqrt(scores[at]));

                for (std::size_t truth = 0; truth < count; ++truth)
                {
                    const std::size_t box = image * max_boxes
                                          + static_cast<std::size_t>(truths_[truth]);
                    const std::size_t label = static_cast<std::size_t>(inputs.gt_labels[box]);
                    const float probability = std::sqrt(scores[label]);
                    const float class_cost = background + clamped_log_complement(probability)
                                           - clamped_log(probability);
                    const float iou =
                        overlap(predicted, inputs.gt_boxes.data() + box * K_BOX_VALUES);
                    const std::size_t cell = k * count + truth;
                    ious_[cell] = iou;
                    costs_[cell] = class_cost
                                 + config_.iou_weight * -std::log(iou + K_IOU_EPSILON)
                                 + (central_[cell] != 0 ? 0.0f : K_OUTSIDE_PENALTY);
                }
            }
        }

        void SimOTAAssigner::match_cheapest()
        {
            const std::size_t count = truths_.size();
            const std::size_t candidates = candidates_.size();
            const std::size_t topk = std::min(static_cast<std::size_t>(config_.candidate_topk),
                                              candidates);
            matches_.assign(candidates * count, 0);

            for (std::size_t truth = 0; truth < count; ++truth)
            {
                ranked_.resize(candidates);
                for (std::size_t k = 0; k < candidates; ++k)
                    ranked_[k] = ious_[k * count + truth];
                std::partial_sort(ranked_.begin(), ranked_.begin() + topk, ranked_.end(),
                                  [](float a, float b) { return a > b; });
                const float sum =
                    std::accumulate(ranked_.begin(), ranked_.begin() + topk, 0.0f);
                const std::size_t taken = std::max<std::size_t>(
                    1, static_cast<std::size_t>(sum));

                order_.resize(candidates);
                std::iota(order_.begin(), order_.end(), std::size_t{0});
                std::partial_sort(order_.begin(), order_.begin() + taken, order_.end(),
                                  [this, truth, count](std::size_t a, std::size_t b)
                {
                    const float left = costs_[a * count + truth];
                    const float right = costs_[b * count + truth];
                    return left < right || (left == right && a < b);
                });
                for (std::size_t rank = 0; rank < taken; ++rank)
                    matches_[order_[rank] * count + truth] = 1;
            }
        }

        void SimOTAAssigner::resolve_conflicts()
        {
            const std::size_t count = truths_.size();
            for (std::size_t k = 0; k < candidates_.size(); ++k)
            {
                std::uint8_t* const row = matches_.data() + k * count;
                if (std::count(row, row + count, std::uint8_t{1}) < 2)
                    continue;

                const float* const costs = costs_.data() + k * count;
                const std::size_t cheapest = static_cast<std::size_t>(
                    std::min_element(costs, costs + count) - costs);
                std::fill(row, row + count, std::uint8_t{0});
                row[cheapest] = 1;
            }
        }

        void SimOTAAssigner::write_targets(const SimOTAInputs& inputs, std::size_t image,
                                           Assignment& assignment) const
        {
            const std::size_t count = truths_.size();
            const std::size_t classes = static_cast<std::size_t>(inputs.classes);
            const std::size_t max_boxes = static_cast<std::size_t>(inputs.max_boxes);

            for (std::size_t k = 0; k < candidates_.size(); ++k)
            {
                const std::uint8_t* const row = matches_.data() + k * count;
                const std::size_t truth =
                    static_cast<std::size_t>(std::find(row, row + count, std::uint8_t{1}) - row);
                if (truth == count)
                    continue;

                const std::size_t cell = image * static_cast<std::size_t>(inputs.anchors)
                                       + static_cast<std::size_t>(candidates_[k]);
                const std::size_t box =
                    image * max_boxes + static_cast<std::size_t>(truths_[truth]);
                const std::int64_t label = inputs.gt_labels[box];

                assignment.foreground_mask[cell] = 1;
                assignment.target_labels[cell] = label;
                assignment.target_indices[cell] = truths_[truth];
                std::copy_n(inputs.gt_boxes.data() + box * K_BOX_VALUES, K_BOX_VALUES,
                            assignment.target_boxes.data() + cell * K_BOX_VALUES);
                assignment.target_scores[cell * classes + static_cast<std::size_t>(label)] =
                    ious_[k * count + truth];
            }
        }

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
