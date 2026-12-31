/**************************************************************************/
/* detections_topk.cpp                                                    */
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
 * @file detections_topk.cpp
 * @brief Implements the detections of a one-to-one head: the best scores and a confidence floor.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/detections_topk.md
 */

#include <SushiAI/vision/detect/detections_topk.hpp>

#include <algorithm>
#include <cstddef>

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
            /**
             * @brief Selects the best rows of one image after another, reusing its storage.
             *
             * An anchor enters with its best class score. The scores of the anchors that lead are
             * ranked together, so one of them can supply several rows.
             */
            class TopRowSelector final
            {
                public:
                    /** @brief Prepares for images of @p anchors rows and @p rows detections. */
                    TopRowSelector(std::int64_t anchors, std::int64_t num_classes,
                                   std::int64_t rows)
                        : num_classes_(num_classes), rows_(rows),
                          best_scores_(static_cast<std::size_t>(anchors)),
                          leading_scores_(static_cast<std::size_t>(rows * num_classes))
                    {

                    }

                    /** @brief Writes the detections of `[A, 4]` boxes and `[A, C]` scores. */
                    void select(const float* boxes, const float* scores, float* detections)
                    {
                        for (std::size_t anchor = 0; anchor < best_scores_.size(); ++anchor)
                        {
                            const float* const row = class_scores(scores, anchor);
                            best_scores_[anchor] =
                                *std::min_element(row, row + num_classes_, ranks_above);
                        }
                        select_top_k(best_scores_, rows_, leaders_);

                        float* gathered = leading_scores_.data();
                        for (const std::int64_t anchor : leaders_)
                            gathered = std::copy_n(
                                class_scores(scores, static_cast<std::size_t>(anchor)),
                                num_classes_, gathered);
                        select_top_k(leading_scores_, rows_, pairs_);

                        for (const std::int64_t pair : pairs_)
                        {
                            const std::int64_t anchor =
                                leaders_[static_cast<std::size_t>(pair / num_classes_)];
                            std::copy_n(boxes + anchor * K_BOX_VALUES, K_BOX_VALUES, detections);
                            detections[K_DETECTION_SCORE] =
                                leading_scores_[static_cast<std::size_t>(pair)];
                            detections[K_DETECTION_CLASS] =
                                static_cast<float>(pair % num_classes_);
                            detections += K_DETECTION_VALUES;
                        }
                    }

                private:
                    /** @brief Returns the class scores of @p anchor. */
                    [[nodiscard]] const float* class_scores(const float* scores,
                                                            std::size_t anchor) const noexcept
                    {
                        return scores + anchor * static_cast<std::size_t>(num_classes_);
                    }

                    std::int64_t num_classes_;          /**< Classes, C. */
                    std::int64_t rows_;                 /**< Detections per image, k. */
                    std::vector<float> best_scores_;    /**< The best score of each anchor. */
                    std::vector<float> leading_scores_; /**< `[k, C]` scores of the leaders. */
                    std::vector<std::int64_t> leaders_; /**< The k anchors of best score. */
                    std::vector<std::int64_t> pairs_;   /**< The k best of leading_scores_. */
            };

            /** @brief Returns InvalidDescription unless the inputs hold what @p shape says. */
            [[nodiscard]] Status check_inputs(std::size_t boxes, std::size_t scores,
                                              const PredictionShape& shape) noexcept
            {
                const std::size_t rows = static_cast<std::size_t>(shape.batch * shape.anchors);
                SA_FAIL_IF(boxes != rows * K_BOX_VALUES
                               || scores != rows * static_cast<std::size_t>(shape.num_classes),
                           StatusCode::InvalidDescription,
                           "the top-k reads [{}, {}, 4] boxes and [{}, {}, {}] scores; got {} "
                           "and {} values",
                           shape.batch, shape.anchors, shape.batch, shape.anchors,
                           shape.num_classes, boxes, scores);
                return Status();
            }
        } // namespace

        Result<std::int64_t> count_top_detections(const PredictionShape& shape,
                                                  std::int64_t max_detections) noexcept
        {
            SA_FAIL_IF(shape.batch < 1 || shape.anchors < 1 || shape.num_classes < 1
                           || max_detections < 1,
                       StatusCode::InvalidDescription,
                       "the top-k takes positive extents; got {} images, {} anchors, {} classes "
                       "and a limit of {}",
                       shape.batch, shape.anchors, shape.num_classes, max_detections);
            return std::min(shape.anchors, max_detections);
        }

        Status select_top_detections(SushiRuntime::span<const float> boxes,
                                     SushiRuntime::span<const float> scores,
                                     const PredictionShape& shape, std::int64_t max_detections,
                                     SushiRuntime::span<float> detections) noexcept
        {
            SA_TRY_ASSIGN(const std::int64_t rows, count_top_detections(shape, max_detections));
            SA_TRY(check_inputs(boxes.size(), scores.size(), shape));

            const std::int64_t image_values =
                rows * static_cast<std::int64_t>(K_DETECTION_VALUES);
            SA_FAIL_IF(static_cast<std::int64_t>(detections.size()) != shape.batch * image_values,
                       StatusCode::InvalidDescription,
                       "the top-k writes [{}, {}, 6] detections; got {} values", shape.batch, rows,
                       detections.size());

            TopRowSelector selector(shape.anchors, shape.num_classes, rows);
            const std::int64_t box_values =
                shape.anchors * static_cast<std::int64_t>(K_BOX_VALUES);
            const std::int64_t score_values = shape.anchors * shape.num_classes;
            for (std::int64_t image = 0; image < shape.batch; ++image)
                selector.select(boxes.data() + image * box_values,
                                scores.data() + image * score_values,
                                detections.data() + image * image_values);
            return Status();
        }

        Status select_top_detections(const LabelledBoxes& rows, std::int64_t max_detections,
                                     std::vector<std::vector<float>>& detections) noexcept
        {
            SA_FAIL_IF(max_detections < 1, StatusCode::InvalidDescription,
                       "the top-k of labelled boxes takes a positive limit; got {}",
                       max_detections);
            SA_TRY(check_labelled_boxes(rows));

            detections.resize(rows.counts.size());
            std::vector<std::int64_t> best;
            std::size_t first = 0;
            for (std::size_t image = 0; image < detections.size(); ++image)
            {
                const std::size_t count = static_cast<std::size_t>(rows.counts[image]);
                select_top_k({rows.scores.data() + first, count},
                             std::min(rows.counts[image], max_detections), best);

                detections[image].resize(best.size() * K_DETECTION_VALUES);
                float* row = detections[image].data();
                for (const std::int64_t place : best)
                {
                    const std::size_t from = first + static_cast<std::size_t>(place);
                    xywh_to_xyxy({rows.boxes.data() + from * K_BOX_VALUES, K_BOX_VALUES},
                                 {row, K_BOX_VALUES});
                    row[K_DETECTION_SCORE] = rows.scores[from];
                    row[K_DETECTION_CLASS] = static_cast<float>(rows.classes[from]);
                    row += K_DETECTION_VALUES;
                }
                first += count;
            }
            return Status();
        }

        Status keep_confident_detections(SushiRuntime::span<const float> detections,
                                         std::int64_t batch, float confidence_threshold,
                                         std::vector<std::vector<float>>& kept) noexcept
        {
            SA_FAIL_IF(batch < 1, StatusCode::InvalidDescription,
                       "the confidence filter takes a positive batch; got {}", batch);
            SA_FAIL_IF(!(confidence_threshold >= 0.0f && confidence_threshold <= 1.0f),
                       StatusCode::InvalidDescription,
                       "the confidence filter takes a threshold in [0, 1]; got {}",
                       confidence_threshold);

            const std::size_t images = static_cast<std::size_t>(batch);
            SA_FAIL_IF(detections.size() % (images * K_DETECTION_VALUES) != 0,
                       StatusCode::InvalidDescription,
                       "the confidence filter reads [{}, k, 6] detections; got {} values", batch,
                       detections.size());

            const std::size_t image_values = detections.size() / images;
            kept.resize(images);
            for (std::size_t image = 0; image < images; ++image)
            {
                std::vector<float>& rows = kept[image];
                rows.clear();
                const float* const end = detections.data() + (image + 1) * image_values;
                for (const float* row = end - image_values; row != end; row += K_DETECTION_VALUES)
                {
                    if (row[K_DETECTION_SCORE] > confidence_threshold)
                        rows.insert(rows.end(), row, row + K_DETECTION_VALUES);
                }
            }
            return Status();
        }

    } // namespace Vision::Detect
} // namespace SushiAI
