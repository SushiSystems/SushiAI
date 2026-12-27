/**************************************************************************/
/* average_precision.cpp                                                  */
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
 * @file average_precision.cpp
 * @brief Implements the matching of detections to ground truth and the table made of it.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/average_precision.md
 */

#include <SushiAI/vision/detect/average_precision.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>
#include <SushiAI/vision/detect/iou.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        namespace
        {
            /** @brief Holds the first integer that float32 may round to a neighbour. */
            constexpr float K_CLASS_LIMIT = 16777216.0f;

            /** @brief Holds how many confidence points the F1 is averaged over on each side. */
            constexpr std::int64_t K_SMOOTHING_REACH = 50;

            /** @brief Returns whether @p value is a class index a detection can carry. */
            [[nodiscard]] bool is_class_index(float value) noexcept
            {
                return value >= 0.0f && value < K_CLASS_LIMIT && std::floor(value) == value;
            }

            /** @brief Returns InvalidDescription for a ground truth that cannot be matched. */
            [[nodiscard]] Status check_truth(
                SushiRuntime::span<const float> boxes,
                SushiRuntime::span<const std::int64_t> classes) noexcept
            {
                SA_FAIL_IF(boxes.size() != classes.size() * K_BOX_VALUES,
                           StatusCode::InvalidDescription,
                           "ground truth comes as [M, 4] boxes and [M] classes; got {} values and "
                           "{} classes",
                           boxes.size(), classes.size());

                for (std::size_t box = 0; box < classes.size(); ++box)
                    SA_FAIL_IF(classes[box] < 0, StatusCode::InvalidDescription,
                               "ground-truth box {} has the negative class {}", box, classes[box]);
                return Status();
            }

            /** @brief Returns InvalidDescription for detections that cannot be ranked. */
            [[nodiscard]] Status check_detections(
                SushiRuntime::span<const float> detections) noexcept
            {
                SA_FAIL_IF(detections.size() % K_DETECTION_VALUES != 0,
                           StatusCode::InvalidDescription,
                           "detections come as [N, 6] rows; got {} values", detections.size());

                for (std::size_t at = 0; at < detections.size(); at += K_DETECTION_VALUES)
                {
                    const float score = detections[at + K_DETECTION_SCORE];
                    const float label = detections[at + K_DETECTION_CLASS];
                    SA_FAIL_IF(!std::isfinite(score), StatusCode::InvalidDescription,
                               "detection {} has a score of {}, which cannot be ranked",
                               at / K_DETECTION_VALUES, score);
                    SA_FAIL_IF(!is_class_index(label), StatusCode::InvalidDescription,
                               "detection {} has the class {}, which is not a class index",
                               at / K_DETECTION_VALUES, label);
                }
                return Status();
            }

            /** @brief Holds the ground-truth box a detection claims. */
            struct Claim
            {
                std::size_t box = 0; /**< Row of the box. */
                float iou = -1.0f;   /**< IoU with it, -1 when there is no box to claim. */
            };

            /** @brief Returns the box of @p row's class it overlaps most, the last of equals. */
            [[nodiscard]] Claim find_claim(const float* row,
                                           SushiRuntime::span<const float> boxes,
                                           SushiRuntime::span<const std::int64_t> classes) noexcept
            {
                const std::int64_t label = static_cast<std::int64_t>(row[K_DETECTION_CLASS]);
                Claim claim;
                for (std::size_t box = 0; box < classes.size(); ++box)
                {
                    if (classes[box] != label)
                        continue;

                    const float iou = intersection_over_union(
                        {row, K_BOX_VALUES}, {boxes.data() + box * K_BOX_VALUES, K_BOX_VALUES});
                    if (iou >= claim.iou)
                        claim = {box, iou};
                }
                return claim;
            }

            /** @brief Writes the flags of checked @p detections, one row of ten per detection. */
            void write_matches(SushiRuntime::span<const float> detections,
                               SushiRuntime::span<const float> boxes,
                               SushiRuntime::span<const std::int64_t> classes,
                               std::uint8_t* correct)
            {
                std::vector<Claim> claims;
                claims.reserve(detections.size() / K_DETECTION_VALUES);
                for (std::size_t at = 0; at < detections.size(); at += K_DETECTION_VALUES)
                    claims.push_back(find_claim(detections.data() + at, boxes, classes));

                std::vector<std::uint8_t> is_taken(classes.size());
                for (std::size_t level = 0; level < K_IOU_THRESHOLD_COUNT; ++level)
                {
                    std::fill(is_taken.begin(), is_taken.end(), std::uint8_t{0});
                    for (std::size_t row = 0; row < claims.size(); ++row)
                    {
                        const Claim& claim = claims[row];
                        const bool is_match =
                            claim.iou >= K_IOU_THRESHOLDS[level] && is_taken[claim.box] == 0;
                        if (is_match)
                            is_taken[claim.box] = 1;
                        correct[row * K_IOU_THRESHOLD_COUNT + level] = is_match ? 1 : 0;
                    }
                }
            }

            /** @brief Returns the value at @p x of the line through (x0, y0) and (x1, y1). */
            [[nodiscard]] double read_line(double x, double x0, double y0, double x1,
                                           double y1) noexcept
            {
                return y0 + (y1 - y0) * ((x - x0) / (x1 - x0));
            }

            /** @brief Holds recall and precision after each detection of one class. */
            struct RankingCurve
            {
                std::vector<double> recall;    /**< Matches so far over the class's boxes. */
                std::vector<double> precision; /**< Matches so far over the detections so far. */
            };

            /** @brief Returns the curve down @p ranking at the IoU threshold @p level. */
            [[nodiscard]] RankingCurve trace_curve(const std::vector<std::size_t>& ranking,
                                                   const std::vector<std::uint8_t>& correct,
                                                   std::size_t level, std::int64_t instances)
            {
                RankingCurve curve;
                curve.recall.reserve(ranking.size());
                curve.precision.reserve(ranking.size());
                std::int64_t matches = 0;
                for (const std::size_t detection : ranking)
                {
                    matches += correct[detection * K_IOU_THRESHOLD_COUNT + level];
                    const double found = static_cast<double>(matches);
                    curve.recall.push_back(found / static_cast<double>(instances));
                    curve.precision.push_back(found
                                              / static_cast<double>(curve.precision.size() + 1));
                }
                return curve;
            }

            /** @brief Holds recall and precision of one class at each confidence point. */
            struct ConfidenceCurve
            {
                std::vector<double> recall;    /**< K_CONFIDENCE_POINTS values. */
                std::vector<double> precision; /**< K_CONFIDENCE_POINTS values. */
            };

            /** @brief Returns the confidence of sample @p point, from 0 to 1. */
            [[nodiscard]] double confidence_at(std::size_t point) noexcept
            {
                return static_cast<double>(point) / static_cast<double>(K_CONFIDENCE_POINTS - 1);
            }

            /**
             * @brief Returns @p curve sampled at every confidence point, by linear interpolation
             *        between the scores of @p ranking.
             *
             * Above the best score nothing is detected, so recall is 0 and precision 1; below the
             * worst the last values hold.
             */
            [[nodiscard]] ConfidenceCurve sample_by_confidence(
                const RankingCurve& curve, const std::vector<std::size_t>& ranking,
                const std::vector<float>& scores)
            {
                ConfidenceCurve sampled;
                sampled.recall.assign(K_CONFIDENCE_POINTS, 0.0);
                sampled.precision.assign(K_CONFIDENCE_POINTS, 1.0);

                std::size_t passed = 0;
                for (std::size_t point = K_CONFIDENCE_POINTS; point-- > 0;)
                {
                    const double confidence = confidence_at(point);
                    while (passed < ranking.size()
                           && static_cast<double>(scores[ranking[passed]]) >= confidence)
                        ++passed;
                    if (passed == 0)
                        continue;

                    const std::size_t last = passed - 1;
                    double recall = curve.recall[last];
                    double precision = curve.precision[last];
                    if (passed < ranking.size())
                    {
                        const double above = static_cast<double>(scores[ranking[last]]);
                        const double below = static_cast<double>(scores[ranking[passed]]);
                        recall = read_line(confidence, above, recall, below,
                                           curve.recall[passed]);
                        precision = read_line(confidence, above, precision, below,
                                              curve.precision[passed]);
                    }
                    sampled.recall[point] = recall;
                    sampled.precision[point] = precision;
                }
                return sampled;
            }

            /** @brief Returns the harmonic mean of @p recall and @p precision, 0 for two zeros. */
            [[nodiscard]] double f1_score(double recall, double precision) noexcept
            {
                return 2.0 * recall * precision / (recall + precision + K_METRIC_EPS);
            }

            /**
             * @brief Returns the confidence point where the F1 summed over @p curves, averaged over
             *        its neighbourhood, is largest; the lowest of equals.
             */
            [[nodiscard]] std::size_t find_operating_point(
                const std::vector<ConfidenceCurve>& curves)
            {
                std::vector<double> summed(K_CONFIDENCE_POINTS, 0.0);
                for (const ConfidenceCurve& curve : curves)
                    for (std::size_t point = 0; point < K_CONFIDENCE_POINTS; ++point)
                        summed[point] += f1_score(curve.recall[point], curve.precision[point]);

                const std::int64_t last = static_cast<std::int64_t>(K_CONFIDENCE_POINTS) - 1;
                std::size_t best = 0;
                double best_sum = -1.0;
                for (std::int64_t point = 0; point <= last; ++point)
                {
                    // Past either end the window reads the end value again.
                    double window = 0.0;
                    for (std::int64_t at = point - K_SMOOTHING_REACH;
                         at <= point + K_SMOOTHING_REACH; ++at)
                        window += summed[static_cast<std::size_t>(
                            std::clamp(at, std::int64_t{0}, last))];
                    if (window > best_sum)
                    {
                        best = static_cast<std::size_t>(point);
                        best_sum = window;
                    }
                }
                return best;
            }

            /** @brief Returns the row of class @p label, or the end when it has no ground truth. */
            [[nodiscard]] std::vector<ClassMetrics>::iterator find_row(
                std::vector<ClassMetrics>& rows, std::int64_t label) noexcept
            {
                const auto row = std::lower_bound(rows.begin(), rows.end(), label,
                                                  [](const ClassMetrics& left, std::int64_t right)
                {
                    return left.label < right;
                });
                return row != rows.end() && row->label == label ? row : rows.end();
            }

            /** @brief Returns one row per class of @p truth_classes, its two counts filled in. */
            [[nodiscard]] std::vector<ClassMetrics> count_classes(
                std::vector<std::int64_t> truth_classes,
                const std::vector<std::int64_t>& image_classes)
            {
                std::sort(truth_classes.begin(), truth_classes.end());

                std::vector<ClassMetrics> rows;
                for (const std::int64_t label : truth_classes)
                {
                    if (rows.empty() || rows.back().label != label)
                    {
                        rows.emplace_back();
                        rows.back().label = label;
                    }
                    ++rows.back().instances;
                }
                for (const std::int64_t label : image_classes)
                    ++find_row(rows, label)->images;
                return rows;
            }

            /** @brief Returns, for each of @p rows, its detections by falling score, stable. */
            [[nodiscard]] std::vector<std::vector<std::size_t>> rank_by_class(
                std::vector<ClassMetrics>& rows, const std::vector<float>& scores,
                const std::vector<std::int64_t>& classes)
            {
                std::vector<std::size_t> order(scores.size());
                std::iota(order.begin(), order.end(), std::size_t{0});
                std::stable_sort(order.begin(), order.end(),
                                 [&scores](std::size_t left, std::size_t right)
                {
                    return scores[left] > scores[right];
                });

                std::vector<std::vector<std::size_t>> rankings(rows.size());
                for (const std::size_t detection : order)
                {
                    const auto row = find_row(rows, classes[detection]);
                    if (row != rows.end())
                        rankings[static_cast<std::size_t>(row - rows.begin())].push_back(detection);
                }
                return rankings;
            }

            /** @brief Returns the area under @p curve, whose two arrays are of equal length. */
            [[nodiscard]] double integrate_curve(SushiRuntime::span<const double> recall,
                                                 SushiRuntime::span<const double> precision)
            {
                // Precision is 0 past the last recall; an empty curve falls from 1 to 0.
                const std::size_t count = recall.size() + 2;
                std::vector<double> reached(count);
                std::vector<double> envelope(count);
                reached.front() = 0.0;
                envelope.front() = 1.0;
                std::copy(recall.begin(), recall.end(), reached.begin() + 1);
                std::copy(precision.begin(), precision.end(), envelope.begin() + 1);
                reached.back() = recall.empty() ? 1.0 : reached[count - 2];
                envelope.back() = 0.0;
                for (std::size_t at = count - 1; at-- > 0;)
                    envelope[at] = std::max(envelope[at], envelope[at + 1]);

                const double intervals = static_cast<double>(K_RECALL_POINTS - 1);
                double area = 0.0;
                double previous = 0.0;
                std::size_t next = 1;
                for (std::size_t point = 0; point < K_RECALL_POINTS; ++point)
                {
                    const double x = static_cast<double>(point) / intervals;
                    while (next < count && reached[next] <= x)
                        ++next;
                    const double height =
                        next == count ? 0.0
                                      : read_line(x, reached[next - 1], envelope[next - 1],
                                                  reached[next], envelope[next]);
                    if (point > 0)
                        area += 0.5 * (previous + height) / intervals;
                    previous = height;
                }
                return area;
            }

            /** @brief Fills the two AP columns of @p row and returns its confidence curve. */
            [[nodiscard]] ConfidenceCurve measure_class(ClassMetrics& row,
                                                        const std::vector<std::size_t>& ranking,
                                                        const std::vector<float>& scores,
                                                        const std::vector<std::uint8_t>& correct)
            {
                ConfidenceCurve sampled;
                double sum = 0.0;
                for (std::size_t level = 0; level < K_IOU_THRESHOLD_COUNT; ++level)
                {
                    const RankingCurve curve = trace_curve(ranking, correct, level, row.instances);
                    const double area = integrate_curve(curve.recall, curve.precision);
                    sum += area;
                    if (level == 0)
                    {
                        row.ap50 = area;
                        sampled = sample_by_confidence(curve, ranking, scores);
                    }
                }
                row.ap50_95 = sum / static_cast<double>(K_IOU_THRESHOLD_COUNT);
                return sampled;
            }

            /** @brief Returns the mean of the column @p value of @p rows. */
            [[nodiscard]] double mean_of(const std::vector<ClassMetrics>& rows,
                                         double ClassMetrics::*value) noexcept
            {
                double sum = 0.0;
                for (const ClassMetrics& row : rows)
                    sum += row.*value;
                return sum / static_cast<double>(rows.size());
            }
        } // namespace

        Status match_detections(SushiRuntime::span<const float> detections,
                                SushiRuntime::span<const float> truth_boxes,
                                SushiRuntime::span<const std::int64_t> truth_classes,
                                SushiRuntime::span<std::uint8_t> correct) noexcept
        {
            SA_TRY(check_truth(truth_boxes, truth_classes));
            SA_TRY(check_detections(detections));

            const std::size_t rows = detections.size() / K_DETECTION_VALUES;
            SA_FAIL_IF(correct.size() != rows * K_IOU_THRESHOLD_COUNT,
                       StatusCode::InvalidDescription,
                       "the match flags of {} detections need {} values; got {}", rows,
                       rows * K_IOU_THRESHOLD_COUNT, correct.size());

            write_matches(detections, truth_boxes, truth_classes, correct.data());
            return Status();
        }

        Result<double> integrate_precision(SushiRuntime::span<const double> recall,
                                           SushiRuntime::span<const double> precision) noexcept
        {
            SA_FAIL_IF(recall.size() != precision.size(), StatusCode::InvalidDescription,
                       "a curve has one precision per recall; got {} and {}", precision.size(),
                       recall.size());
            return integrate_curve(recall, precision);
        }

        Status AveragePrecision::add_image(
            SushiRuntime::span<const float> detections,
            SushiRuntime::span<const float> truth_boxes,
            SushiRuntime::span<const std::int64_t> truth_classes) noexcept
        {
            SA_TRY(check_truth(truth_boxes, truth_classes));
            SA_TRY(check_detections(detections));

            const std::size_t stored = correct_.size();
            const std::size_t rows = detections.size() / K_DETECTION_VALUES;
            correct_.resize(stored + rows * K_IOU_THRESHOLD_COUNT);
            write_matches(detections, truth_boxes, truth_classes, correct_.data() + stored);

            for (std::size_t at = 0; at < detections.size(); at += K_DETECTION_VALUES)
            {
                scores_.push_back(detections[at + K_DETECTION_SCORE]);
                classes_.push_back(
                    static_cast<std::int64_t>(detections[at + K_DETECTION_CLASS]));
            }

            truth_classes_.insert(truth_classes_.end(), truth_classes.begin(),
                                  truth_classes.end());
            std::vector<std::int64_t> present(truth_classes.begin(), truth_classes.end());
            std::sort(present.begin(), present.end());
            image_classes_.insert(image_classes_.end(), present.begin(),
                                  std::unique(present.begin(), present.end()));
            ++images_;
            return Status();
        }

        MetricsSummary AveragePrecision::summarize() const noexcept
        {
            MetricsSummary summary;
            summary.images = images_;
            summary.instances = static_cast<std::int64_t>(truth_classes_.size());
            summary.classes = count_classes(truth_classes_, image_classes_);
            if (summary.classes.empty())
                return summary;

            const auto rankings = rank_by_class(summary.classes, scores_, classes_);
            std::vector<std::size_t> detected;
            std::vector<ConfidenceCurve> curves;
            for (std::size_t row = 0; row < rankings.size(); ++row)
            {
                if (rankings[row].empty())
                    continue;

                detected.push_back(row);
                curves.push_back(
                    measure_class(summary.classes[row], rankings[row], scores_, correct_));
            }

            const std::size_t point = find_operating_point(curves);
            for (std::size_t at = 0; at < detected.size(); ++at)
            {
                summary.classes[detected[at]].precision = curves[at].precision[point];
                summary.classes[detected[at]].recall = curves[at].recall[point];
            }

            summary.precision = mean_of(summary.classes, &ClassMetrics::precision);
            summary.recall = mean_of(summary.classes, &ClassMetrics::recall);
            summary.map50 = mean_of(summary.classes, &ClassMetrics::ap50);
            summary.map50_95 = mean_of(summary.classes, &ClassMetrics::ap50_95);
            return summary;
        }

        void AveragePrecision::clear() noexcept
        {
            images_ = 0;
            scores_.clear();
            classes_.clear();
            correct_.clear();
            truth_classes_.clear();
            image_classes_.clear();
        }

        std::int64_t AveragePrecision::image_count() const noexcept
        {
            return images_;
        }

    } // namespace Vision::Detect
} // namespace SushiAI
