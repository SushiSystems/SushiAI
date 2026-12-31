/**************************************************************************/
/* detections_nms.cpp                                                     */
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
 * @file detections_nms.cpp
 * @brief Implements the greedy suppression and the detections it leaves in each image.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/detections_nms.md
 */

#include <SushiAI/vision/detect/detections_nms.hpp>

#include <algorithm>
#include <cstddef>
#include <utility>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/float_order.hpp>
#include <SushiAI/vision/detect/top_k.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        namespace
        {
            /** @brief Returns the four values of row @p row of `[N, 4]` boxes. */
            [[nodiscard]] SushiRuntime::span<const float> box_at(
                SushiRuntime::span<const float> boxes, std::size_t row) noexcept
            {
                return SushiRuntime::span<const float>(boxes.data() + row * K_BOX_VALUES,
                                                       K_BOX_VALUES);
            }

            /** @brief Holds one measure and the value of it above which a box is suppressed. */
            struct SuppressionRule
            {
                float threshold = 0.0f;                                     /**< The limit. */
                SuppressionCriterion criterion = SuppressionCriterion::IoU; /**< The measure. */
                float distance_exponent = K_DEFAULT_DISTANCE_EXPONENT; /**< DistanceIoU only. */

                /** @brief Returns whether the two boxes may both stay; a NaN measure says no. */
                [[nodiscard]] bool allows(SushiRuntime::span<const float> kept,
                                          SushiRuntime::span<const float> candidate) const noexcept
                {
                    return measure_suppression(kept, candidate, criterion, distance_exponent)
                        <= threshold;
                }
            };

            /**
             * @brief Writes the first @p limit rows, best score first, that every row written
             *        before them allows.
             */
            void keep_allowed(SushiRuntime::span<const float> boxes,
                              SushiRuntime::span<const float> scores, const SuppressionRule& rule,
                              std::size_t limit, std::vector<std::int64_t>& kept)
            {
                SA_FATAL_IF(boxes.size() != scores.size() * K_BOX_VALUES,
                            "a suppression needs [N, 4] boxes for [N] scores; got {} and {} "
                            "values",
                            boxes.size(), scores.size());
                SA_FATAL_IF(rule.criterion != SuppressionCriterion::IoU
                                && rule.criterion != SuppressionCriterion::DistanceIoU,
                            "a suppression criterion must be IoU or DistanceIoU; got {}",
                            static_cast<int>(rule.criterion));

                std::vector<std::int64_t> ranking;
                select_top_k(scores, static_cast<std::int64_t>(scores.size()), ranking);

                kept.clear();
                for (const std::int64_t row : ranking)
                {
                    if (kept.size() == limit)
                        break;

                    const std::size_t candidate = static_cast<std::size_t>(row);
                    if (scores[candidate] == 0.0f)
                        continue;

                    const auto allows_candidate = [&](std::int64_t earlier)
                    {
                        return rule.allows(box_at(boxes, static_cast<std::size_t>(earlier)),
                                           box_at(boxes, candidate));
                    };
                    if (std::all_of(kept.begin(), kept.end(), allows_candidate))
                        kept.push_back(row);
                }
            }

            /** @brief Holds the boxes of one image that enter the suppression. */
            struct Candidates
            {
                std::vector<float> scores;          /**< One score per candidate. */
                std::vector<std::int64_t> anchors;  /**< The anchor of each. */
                std::vector<std::int64_t> classes;  /**< The class of each. */

                /** @brief Appends @p anchor under @p label when its score passes @p floor. */
                void offer(std::int64_t anchor, std::int64_t label, float score, float floor)
                {
                    if (!(score > floor))
                        return;

                    scores.push_back(score);
                    anchors.push_back(anchor);
                    classes.push_back(label);
                }

                /** @brief Drops every candidate and keeps the storage. */
                void clear() noexcept
                {
                    scores.clear();
                    anchors.clear();
                    classes.clear();
                }
            };

            /** @brief Holds one image's part of a batch. */
            struct ImageView
            {
                const float* boxes;       /**< `[A, 4]`, centre and size. */
                const float* scores;      /**< `[A, C]`. */
                std::int64_t anchors;     /**< A. */
                std::int64_t num_classes; /**< C. */
            };

            /** @brief Returns the class of the largest score, the first of equals, NaN last. */
            [[nodiscard]] std::int64_t best_class(const float* scores,
                                                  std::int64_t num_classes) noexcept
            {
                const float* const best =
                    std::min_element(scores, scores + num_classes, ranks_above);
                return static_cast<std::int64_t>(best - scores);
            }

            /** @brief Fills @p found with the anchor and class pairs @p config lets in. */
            void collect(const ImageView& image, const NMSConfig& config, Candidates& found)
            {
                found.clear();
                for (std::int64_t anchor = 0; anchor < image.anchors; ++anchor)
                {
                    const float* const row = image.scores + anchor * image.num_classes;
                    std::int64_t first = 0;
                    std::int64_t last = image.num_classes;
                    if (config.label_mode == LabelMode::BestClass)
                    {
                        first = best_class(row, image.num_classes);
                        last = first + 1;
                    }
                    for (std::int64_t label = first; label < last; ++label)
                        found.offer(anchor, label, row[label], config.confidence_threshold);
                }
            }

            /** @brief Reduces @p found to its @p limit best scores, best first. */
            void keep_best(Candidates& found, std::int64_t limit)
            {
                if (static_cast<std::int64_t>(found.scores.size()) <= limit)
                    return;

                std::vector<std::int64_t> best;
                select_top_k(found.scores, limit, best);

                Candidates reduced;
                for (const std::int64_t row : best)
                {
                    const std::size_t at = static_cast<std::size_t>(row);
                    reduced.scores.push_back(found.scores[at]);
                    reduced.anchors.push_back(found.anchors[at]);
                    reduced.classes.push_back(found.classes[at]);
                }
                found = std::move(reduced);
            }

            /** @brief Returns `[n, 4]` corners of @p found among @p boxes, shifted by class. */
            [[nodiscard]] std::vector<float> shifted_corners(const float* boxes,
                                                             const Candidates& found, float offset)
            {
                std::vector<float> corners(found.anchors.size() * K_BOX_VALUES);
                for (std::size_t row = 0; row < found.anchors.size(); ++row)
                {
                    float* const corner = corners.data() + row * K_BOX_VALUES;
                    xywh_to_xyxy({boxes + found.anchors[row] * K_BOX_VALUES, K_BOX_VALUES},
                                 {corner, K_BOX_VALUES});

                    const float shift = static_cast<float>(found.classes[row]) * offset;
                    for (std::size_t value = 0; value < K_BOX_VALUES; ++value)
                        corner[value] += shift;
                }
                return corners;
            }

            /** @brief Returns the `[n, 6]` detections of the candidates @p found in one image. */
            [[nodiscard]] std::vector<float> detect_candidates(const float* boxes,
                                                               const NMSConfig& config,
                                                               Candidates& found)
            {
                keep_best(found, config.max_candidates);

                const bool is_aware = config.class_mode == ClassMode::ClassAware;
                const std::vector<float> corners =
                    shifted_corners(boxes, found, is_aware ? config.class_offset : 0.0f);
                std::vector<std::int64_t> kept;
                keep_allowed(corners, found.scores,
                             {config.iou_threshold, config.criterion, config.distance_exponent},
                             static_cast<std::size_t>(config.max_detections), kept);

                std::vector<float> rows(kept.size() * K_DETECTION_VALUES);
                for (std::size_t at = 0; at < kept.size(); ++at)
                {
                    const std::size_t from = static_cast<std::size_t>(kept[at]);
                    float* const row = rows.data() + at * K_DETECTION_VALUES;
                    xywh_to_xyxy({boxes + found.anchors[from] * K_BOX_VALUES, K_BOX_VALUES},
                                 {row, K_BOX_VALUES});
                    row[K_DETECTION_SCORE] = found.scores[from];
                    row[K_DETECTION_CLASS] = static_cast<float>(found.classes[from]);
                }
                return rows;
            }

            /** @brief Returns InvalidDescription unless the arrays hold what @p shape says. */
            [[nodiscard]] Status check_arrays(std::size_t boxes, std::size_t scores,
                                              const PredictionShape& shape) noexcept
            {
                SA_FAIL_IF(shape.batch < 1 || shape.anchors < 1 || shape.num_classes < 1,
                           StatusCode::InvalidDescription,
                           "suppression takes positive extents; got {} images, {} anchors and {} "
                           "classes",
                           shape.batch, shape.anchors, shape.num_classes);

                const std::size_t rows = static_cast<std::size_t>(shape.batch * shape.anchors);
                SA_FAIL_IF(boxes != rows * K_BOX_VALUES
                               || scores != rows * static_cast<std::size_t>(shape.num_classes),
                           StatusCode::InvalidDescription,
                           "suppression reads [{}, {}, 4] boxes and [{}, {}, {}] scores; got {} "
                           "and {} values",
                           shape.batch, shape.anchors, shape.batch, shape.anchors,
                           shape.num_classes, boxes, scores);
                return Status();
            }

            /** @brief Returns whether @p threshold lies in [0, 1]; a NaN does not. */
            [[nodiscard]] bool is_fraction(float threshold) noexcept
            {
                return threshold >= 0.0f && threshold <= 1.0f;
            }

            /** @brief Returns InvalidDescription unless @p config can be used. */
            [[nodiscard]] Status check_config(const NMSConfig& config) noexcept
            {
                SA_FAIL_IF(!is_fraction(config.confidence_threshold)
                               || !is_fraction(config.iou_threshold),
                           StatusCode::InvalidDescription,
                           "suppression takes thresholds in [0, 1]; got a confidence of {} and an "
                           "IoU of {}",
                           config.confidence_threshold, config.iou_threshold);
                SA_FAIL_IF(config.max_detections < 1 || config.max_candidates < 1,
                           StatusCode::InvalidDescription,
                           "the limits on detections and candidates must be positive; got {} "
                           "and {}",
                           config.max_detections, config.max_candidates);
                return Status();
            }
        } // namespace

        void suppress_overlaps(SushiRuntime::span<const float> boxes,
                               SushiRuntime::span<const float> scores, float iou_threshold,
                               std::vector<std::int64_t>& kept) noexcept
        {
            suppress_overlaps(boxes, scores, iou_threshold, SuppressionCriterion::IoU,
                              K_DEFAULT_DISTANCE_EXPONENT, kept);
        }

        void suppress_overlaps(SushiRuntime::span<const float> boxes,
                               SushiRuntime::span<const float> scores, float threshold,
                               SuppressionCriterion criterion, float distance_exponent,
                               std::vector<std::int64_t>& kept) noexcept
        {
            keep_allowed(boxes, scores, {threshold, criterion, distance_exponent}, scores.size(),
                         kept);
        }

        Status select_nms_detections(SushiRuntime::span<const float> boxes,
                                     SushiRuntime::span<const float> scores,
                                     const PredictionShape& shape, const NMSConfig& config,
                                     std::vector<std::vector<float>>& detections) noexcept
        {
            SA_TRY(check_arrays(boxes.size(), scores.size(), shape));
            SA_TRY(check_config(config));

            detections.resize(static_cast<std::size_t>(shape.batch));
            const std::size_t box_values = boxes.size() / detections.size();
            const std::size_t score_values = scores.size() / detections.size();
            Candidates found;
            for (std::size_t image = 0; image < detections.size(); ++image)
            {
                const ImageView view{boxes.data() + image * box_values,
                                     scores.data() + image * score_values, shape.anchors,
                                     shape.num_classes};
                collect(view, config, found);
                detections[image] = detect_candidates(view.boxes, config, found);
            }
            return Status();
        }

        Status select_nms_detections(const LabelledBoxes& rows, const NMSConfig& config,
                                     std::vector<std::vector<float>>& detections) noexcept
        {
            SA_TRY(check_labelled_boxes(rows));
            SA_TRY(check_config(config));

            detections.resize(rows.counts.size());
            Candidates found;
            std::size_t first = 0;
            for (std::size_t image = 0; image < detections.size(); ++image)
            {
                found.clear();
                for (std::int64_t row = 0; row < rows.counts[image]; ++row)
                {
                    const std::size_t at = first + static_cast<std::size_t>(row);
                    found.offer(row, rows.classes[at], rows.scores[at],
                                config.confidence_threshold);
                }
                detections[image] =
                    detect_candidates(rows.boxes.data() + first * K_BOX_VALUES, config, found);
                first += static_cast<std::size_t>(rows.counts[image]);
            }
            return Status();
        }

    } // namespace Vision::Detect
} // namespace SushiAI
