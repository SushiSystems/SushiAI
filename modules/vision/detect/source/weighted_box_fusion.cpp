/**************************************************************************/
/* weighted_box_fusion.cpp                                                */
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
 * @file weighted_box_fusion.cpp
 * @brief Implements weighted box fusion over decoded detection rows.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/weighted_box_fusion.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>

#include "view_rows.hpp"

#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/iou.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        namespace
        {
            /** @brief Holds the running sums of one cluster of boxes. */
            struct Cluster
            {
                std::array<double, 4> weighted{}; /**< Sum of score times coordinate. */
                std::array<float, 4> box{};       /**< The weighted mean so far. */
                double score = 0.0;               /**< Sum of the scores. */
                std::int64_t count = 0;           /**< Boxes taken. */
                float label = 0.0f;               /**< The class of the cluster. */
            };

            /** @brief Adds @p row to @p cluster and moves its box to the weighted mean. */
            void join(Cluster& cluster, const float* row) noexcept
            {
                const double score = row[K_DETECTION_SCORE];
                cluster.score += score;
                ++cluster.count;
                for (std::size_t at = 0; at < 4; ++at)
                {
                    cluster.weighted[at] += score * row[at];
                    cluster.box[at] =
                        static_cast<float>(cluster.weighted[at] / cluster.score);
                }
            }

            /** @brief Returns the cluster of @p row's class that overlaps it most, or the end. */
            [[nodiscard]] std::vector<Cluster>::iterator find_cluster(
                std::vector<Cluster>& clusters, const float* row, float threshold) noexcept
            {
                auto best = clusters.end();
                float best_overlap = threshold;
                for (auto it = clusters.begin(); it != clusters.end(); ++it)
                {
                    if (it->label != row[K_DETECTION_CLASS])
                        continue;

                    const float overlap = intersection_over_union(
                        SushiRuntime::span<const float>(it->box.data(), 4),
                        SushiRuntime::span<const float>(row, 4));
                    if (overlap > best_overlap)
                    {
                        best = it;
                        best_overlap = overlap;
                    }
                }
                return best;
            }

            /** @brief Returns the `[m, 6]` rows of @p clusters over @p views views, best first. */
            [[nodiscard]] std::vector<float> write_rows(const std::vector<Cluster>& clusters,
                                                        std::size_t views,
                                                        std::int64_t limit)
            {
                std::vector<std::array<float, K_DETECTION_VALUES>> rows;
                rows.reserve(clusters.size());
                for (const Cluster& cluster : clusters)
                {
                    const double count = static_cast<double>(cluster.count);
                    const double all = static_cast<double>(views);
                    const double score =
                        cluster.score / count * std::min(count, all) / all;
                    rows.push_back({cluster.box[0], cluster.box[1], cluster.box[2],
                                    cluster.box[3], static_cast<float>(score), cluster.label});
                }
                std::stable_sort(rows.begin(), rows.end(), [](const auto& left, const auto& right)
                {
                    return left[K_DETECTION_SCORE] > right[K_DETECTION_SCORE];
                });
                rows.resize(std::min(rows.size(), static_cast<std::size_t>(limit)));

                std::vector<float> values;
                values.reserve(rows.size() * K_DETECTION_VALUES);
                for (const auto& row : rows)
                    values.insert(values.end(), row.begin(), row.end());
                return values;
            }

            /** @brief Returns InvalidDescription unless @p options can be used. */
            [[nodiscard]] Status check_options(const WeightedBoxFusionOptions& options)
            {
                SA_FAIL_IF(!(options.iou_threshold >= 0.0f && options.iou_threshold <= 1.0f) ||
                               !(options.score_threshold >= 0.0f &&
                                 options.score_threshold <= 1.0f),
                           StatusCode::InvalidDescription,
                           "box fusion takes thresholds in [0, 1]; got {} and {}",
                           options.iou_threshold, options.score_threshold);
                SA_FAIL_IF(options.max_detections < 1, StatusCode::InvalidDescription,
                           "box fusion writes at least 1 row; got a limit of {}",
                           options.max_detections);
                return Status();
            }
        } // namespace

        Status fuse_weighted_boxes(SushiRuntime::span<const std::vector<float>> views,
                                   const WeightedBoxFusionOptions& options,
                                   std::vector<float>& fused) noexcept
        {
            SA_TRY(check_options(options));
            SA_TRY(Detail::check_view_rows(views));
            const std::vector<const float*> rows =
                Detail::list_view_rows(views, options.score_threshold);

            std::vector<Cluster> clusters;
            for (const float* row : rows)
            {
                auto found = views.size() > 1
                                 ? find_cluster(clusters, row, options.iou_threshold)
                                 : clusters.end();
                if (found == clusters.end())
                {
                    Cluster started;
                    started.label = row[K_DETECTION_CLASS];
                    clusters.push_back(started);
                    found = std::prev(clusters.end());
                }
                join(*found, row);
            }

            fused = write_rows(clusters, views.size(), options.max_detections);
            return Status();
        }

    } // namespace Vision::Detect
} // namespace SushiAI
