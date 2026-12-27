/**************************************************************************/
/* simota_assigner.cpp                                                    */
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
 * @file simota_assigner.cpp
 * @brief Implements SimOTA: candidates, costs, the dynamic count and the contested cells.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/yolox/simota_assigner.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>

#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/iou.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        namespace
        {
            /** @brief Holds what keeps the logarithm of an IoU finite. */
            constexpr double K_IOU_EPSILON = 1e-8;

            /** @brief Holds the least value a logarithm of the class cost takes. */
            constexpr double K_LEAST_LOG = -100.0;

            /** @brief Marks a candidate no truth holds. */
            constexpr std::size_t K_NO_OWNER = static_cast<std::size_t>(-1);

            /** @brief Returns InvalidDescription unless the arrays fit the extents. */
            [[nodiscard]] Status check_arrays(const SimOTAInputs& inputs) noexcept
            {
                SA_FAIL_IF(inputs.batch < 1 || inputs.anchors < 1 || inputs.classes < 1
                               || inputs.max_boxes < 0,
                           StatusCode::InvalidDescription,
                           "SimOTA takes images, cells and classes above 0 and no negative box "
                           "count; got {}, {}, {} and {}",
                           inputs.batch, inputs.anchors, inputs.classes, inputs.max_boxes);

                const auto cells = static_cast<std::size_t>(inputs.anchors);
                const std::size_t rows = static_cast<std::size_t>(inputs.batch) * cells;
                SA_FAIL_IF(inputs.scores.size() != rows * static_cast<std::size_t>(inputs.classes)
                               || inputs.boxes.size() != rows * K_BOX_VALUES
                               || inputs.centres.size() != cells * 2
                               || inputs.strides.size() != cells,
                           StatusCode::InvalidDescription,
                           "SimOTA over [{}, {}] cells of {} classes got {} scores, {} box values, "
                           "{} centre values and {} strides",
                           inputs.batch, inputs.anchors, inputs.classes, inputs.scores.size(),
                           inputs.boxes.size(), inputs.centres.size(), inputs.strides.size());

                const auto truths = static_cast<std::size_t>(inputs.batch * inputs.max_boxes);
                SA_FAIL_IF(inputs.gt_labels.size() != truths
                               || inputs.gt_boxes.size() != truths * K_BOX_VALUES
                               || inputs.gt_valid.size() != truths,
                           StatusCode::InvalidDescription,
                           "SimOTA over [{}, {}] truths got {} labels, {} box values and {} flags",
                           inputs.batch, inputs.max_boxes, inputs.gt_labels.size(),
                           inputs.gt_boxes.size(), inputs.gt_valid.size());

                return Status();
            }

            /** @brief Returns InvalidDescription for a valid truth of a class out of range. */
            [[nodiscard]] Status check_labels(const SimOTAInputs& inputs) noexcept
            {
                for (std::size_t row = 0; row < inputs.gt_labels.size(); ++row)
                {
                    const std::int64_t label = inputs.gt_labels[row];
                    SA_FAIL_IF(inputs.gt_valid[row] != 0 && (label < 0 || label >= inputs.classes),
                               StatusCode::InvalidDescription,
                               "SimOTA: truth row {} of the batch has class {} of {}", row, label,
                               inputs.classes);
                }

                return Status();
            }

            /** @brief Sizes @p assignment for @p inputs, with every cell background. */
            void clear_assignment(const SimOTAInputs& inputs, Assignment& assignment)
            {
                const auto rows = static_cast<std::size_t>(inputs.batch * inputs.anchors);
                assignment.batch = inputs.batch;
                assignment.anchors = inputs.anchors;
                assignment.num_classes = inputs.classes;
                assignment.foreground_mask.assign(rows, 0);
                assignment.target_boxes.assign(rows * K_BOX_VALUES, 0.0f);
                assignment.target_scores.assign(rows * static_cast<std::size_t>(inputs.classes),
                                                0.0f);
                assignment.target_labels.assign(rows, 0);
                assignment.target_indices.assign(rows, 0);
            }

            /** @brief Tells how a cell centre lies to one truth. */
            struct Position
            {
                bool is_inside; /**< Strictly inside the truth's box. */
                bool is_near;   /**< Strictly inside the square around the truth's centre. */
            };

            /** @brief Places the point @p centre against a truth and its square of a half side. */
            [[nodiscard]] Position locate(const float* centre, const float* truth,
                                          float half_side) noexcept
            {
                const float x = centre[0];
                const float y = centre[1];
                const float middle_x = 0.5f * (truth[0] + truth[2]);
                const float middle_y = 0.5f * (truth[1] + truth[3]);

                return Position{x > truth[0] && x < truth[2] && y > truth[1] && y < truth[3],
                                std::fabs(x - middle_x) < half_side
                                    && std::fabs(y - middle_y) < half_side};
            }

            /** @brief Returns the logarithm of a probability, held at K_LEAST_LOG or above. */
            [[nodiscard]] double held_log(double probability) noexcept
            {
                return std::max(std::log(probability), K_LEAST_LOG);
            }

            /** @brief Holds the class cross entropy of one cell against any one-hot class. */
            class ClassCost final
            {
                public:
                    /** @brief Reads the scores of one cell, each objectness times class. */
                    explicit ClassCost(SushiRuntime::span<const float> scores) noexcept
                        : scores_(scores)
                    {
                        for (const float score : scores)
                            all_absent_ -= held_log(1.0 - root(score));
                    }

                    /** @brief Returns the sum over the classes against the class @p label. */
                    [[nodiscard]] double against(std::size_t label) const noexcept
                    {
                        const double present = root(scores_[label]);
                        return all_absent_ + held_log(1.0 - present) - held_log(present);
                    }

                private:
                    /** @brief Returns the geometric mean the product @p score stands for. */
                    [[nodiscard]] static double root(float score) noexcept
                    {
                        return std::sqrt(static_cast<double>(score));
                    }

                    /// @brief Holds the scores of the cell.
                    SushiRuntime::span<const float> scores_;

                    /// @brief Holds the cross entropy when no class is present.
                    double all_absent_ = 0.0;
            };
        } // namespace

        SimOTAAssigner::SimOTAAssigner(const SimOTAConfig& config) noexcept : config_(config)
        {

        }

        Result<SimOTAAssigner> SimOTAAssigner::make(const SimOTAConfig& config) noexcept
        {
            SA_TRY(validate_simota_config(config, "SimOTAConfig"));
            return SimOTAAssigner(config);
        }

        Status SimOTAAssigner::assign(const SimOTAInputs& inputs, Assignment& assignment) noexcept
        {
            SA_TRY(check_arrays(inputs));
            SA_TRY(check_labels(inputs));

            clear_assignment(inputs, assignment);
            for (std::size_t image = 0; image < static_cast<std::size_t>(inputs.batch); ++image)
            {
                find_candidates(inputs, image);
                if (candidates_.empty())
                    continue;

                price_candidates(inputs, image);
                match_cheapest();
                write_targets(inputs, image, assignment);
            }

            return Status();
        }

        void SimOTAAssigner::find_candidates(const SimOTAInputs& inputs, std::size_t image)
        {
            truths_.clear();
            candidates_.clear();
            central_.clear();

            const auto rows = static_cast<std::size_t>(inputs.max_boxes);
            for (std::size_t row = 0; row < rows; ++row)
                if (inputs.gt_valid[image * rows + row] != 0)
                    truths_.push_back(static_cast<std::int64_t>(row));

            const float* const boxes = inputs.gt_boxes.data() + image * rows * K_BOX_VALUES;
            for (std::int64_t cell = 0; cell < inputs.anchors; ++cell)
            {
                const auto at = static_cast<std::size_t>(cell);
                const float half_side = config_.center_radius * inputs.strides[at];
                bool is_candidate = false;
                for (const std::int64_t truth : truths_)
                {
                    const Position position =
                        locate(inputs.centres.data() + at * 2,
                               boxes + static_cast<std::size_t>(truth) * K_BOX_VALUES, half_side);
                    is_candidate = is_candidate || position.is_inside || position.is_near;
                    central_.push_back(position.is_inside && position.is_near ? 1 : 0);
                }

                if (is_candidate)
                    candidates_.push_back(cell);
                else
                    central_.resize(central_.size() - truths_.size());
            }
        }

        void SimOTAAssigner::price_candidates(const SimOTAInputs& inputs, std::size_t image)
        {
            const auto rows = static_cast<std::size_t>(inputs.max_boxes);
            const auto classes = static_cast<std::size_t>(inputs.classes);
            const std::size_t first_row = image * static_cast<std::size_t>(inputs.anchors);
            const std::size_t first_truth = image * rows;

            ious_.clear();
            costs_.clear();
            for (const std::int64_t cell : candidates_)
            {
                const std::size_t row = first_row + static_cast<std::size_t>(cell);
                const ClassCost class_cost(inputs.scores.subspan(row * classes, classes));
                float predicted[K_BOX_VALUES];
                xywh_to_xyxy(inputs.boxes.subspan(row * K_BOX_VALUES, K_BOX_VALUES), predicted);

                for (const std::int64_t truth : truths_)
                {
                    const std::size_t at = first_truth + static_cast<std::size_t>(truth);
                    const float iou = intersection_over_union(
                        predicted, inputs.gt_boxes.subspan(at * K_BOX_VALUES, K_BOX_VALUES));
                    const double box_cost = -std::log(iou + K_IOU_EPSILON);
                    ious_.push_back(iou);
                    costs_.push_back(
                        class_cost.against(static_cast<std::size_t>(inputs.gt_labels[at]))
                        + config_.iou_weight * box_cost);
                }
            }
        }

        std::size_t SimOTAAssigner::count_matches(std::size_t truth)
        {
            ranked_.clear();
            for (std::size_t pair = truth; pair < ious_.size(); pair += truths_.size())
                ranked_.push_back(ious_[pair]);

            const std::size_t best =
                std::min(ranked_.size(), static_cast<std::size_t>(config_.candidate_topk));
            const auto end = ranked_.begin() + static_cast<std::ptrdiff_t>(best);
            std::partial_sort(ranked_.begin(), end, ranked_.end(), std::greater<float>());
            const double sum = std::accumulate(ranked_.begin(), end, 0.0);

            return std::min(std::max<std::size_t>(static_cast<std::size_t>(sum), 1),
                            ranked_.size());
        }

        bool SimOTAAssigner::is_cheaper(std::size_t left, std::size_t right) const noexcept
        {
            if (central_[left] != central_[right])
                return central_[left] != 0;

            return costs_[left] < costs_[right];
        }

        void SimOTAAssigner::match_cheapest()
        {
            const std::size_t truths = truths_.size();
            owners_.assign(candidates_.size(), K_NO_OWNER);
            order_.resize(candidates_.size());

            for (std::size_t truth = 0; truth < truths; ++truth)
            {
                const std::size_t count = count_matches(truth);
                std::iota(order_.begin(), order_.end(), std::size_t{0});
                std::partial_sort(order_.begin(),
                                  order_.begin() + static_cast<std::ptrdiff_t>(count),
                                  order_.end(), [&](std::size_t a, std::size_t b)
                {
                    const std::size_t left = a * truths + truth;
                    const std::size_t right = b * truths + truth;
                    if (is_cheaper(left, right) || is_cheaper(right, left))
                        return is_cheaper(left, right);

                    return a < b;
                });

                // Truths arrive in row order, so an equal pair leaves the cell with the lower row.
                for (std::size_t rank = 0; rank < count; ++rank)
                {
                    const std::size_t first = order_[rank] * truths;
                    std::size_t& owner = owners_[order_[rank]];
                    if (owner == K_NO_OWNER || is_cheaper(first + truth, first + owner))
                        owner = truth;
                }
            }
        }

        void SimOTAAssigner::write_targets(const SimOTAInputs& inputs, std::size_t image,
                                           Assignment& assignment) const
        {
            const std::size_t first_row = image * static_cast<std::size_t>(inputs.anchors);
            const std::size_t first_truth = image * static_cast<std::size_t>(inputs.max_boxes);
            const auto classes = static_cast<std::size_t>(inputs.classes);

            for (std::size_t at = 0; at < candidates_.size(); ++at)
            {
                const std::size_t owner = owners_[at];
                if (owner == K_NO_OWNER)
                    continue;

                const std::size_t row = first_row + static_cast<std::size_t>(candidates_[at]);
                const std::size_t truth = first_truth + static_cast<std::size_t>(truths_[owner]);
                const std::int64_t label = inputs.gt_labels[truth];
                assignment.foreground_mask[row] = 1;
                assignment.target_labels[row] = label;
                assignment.target_indices[row] = truths_[owner];
                assignment.target_scores[row * classes + static_cast<std::size_t>(label)] =
                    ious_[at * truths_.size() + owner];
                std::copy_n(inputs.gt_boxes.data() + truth * K_BOX_VALUES, K_BOX_VALUES,
                            assignment.target_boxes.data() + row * K_BOX_VALUES);
            }
        }

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
