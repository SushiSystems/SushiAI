/**************************************************************************/
/* box_merger_choice.cpp                                                  */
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
 * @file box_merger_choice.cpp
 * @brief Implements the fusion and the suppression box mergers.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/box_merger_choice.hpp>

#include <algorithm>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

#include "view_rows.hpp"

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/detections_nms.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        namespace
        {
            /** @brief Merges by weighted box fusion. */
            class FusionBoxMerger final : public BoxMerger
            {
                public:
                    /** @brief Stores the settings of every merge. */
                    explicit FusionBoxMerger(const WeightedBoxFusionOptions& options) noexcept
                        : options_(options)
                    {

                    }

                    /** @brief Fuses @p views. */
                    [[nodiscard]] Status merge(SushiRuntime::span<const std::vector<float>> views,
                                               std::vector<float>& merged) const noexcept override
                    {
                        return fuse_weighted_boxes(views, options_, merged);
                    }

                private:
                    /// @brief The settings of the fusion.
                    WeightedBoxFusionOptions options_;
            };

            /** @brief Returns the positions in @p rows that survive suppression within a class. */
            [[nodiscard]] std::vector<std::size_t> suppress_classes(
                const std::vector<const float*>& rows, float iou_threshold)
            {
                std::map<float, std::vector<std::size_t>> classes;
                for (std::size_t at = 0; at < rows.size(); ++at)
                    classes[rows[at][K_DETECTION_CLASS]].push_back(at);

                std::vector<std::size_t> survivors;
                std::vector<float> boxes;
                std::vector<float> scores;
                std::vector<std::int64_t> kept;
                for (const auto& [label, members] : classes)
                {
                    boxes.clear();
                    scores.clear();
                    for (const std::size_t at : members)
                    {
                        boxes.insert(boxes.end(), rows[at], rows[at] + 4);
                        scores.push_back(rows[at][K_DETECTION_SCORE]);
                    }
                    suppress_overlaps(
                        SushiRuntime::span<const float>(boxes.data(), boxes.size()),
                        SushiRuntime::span<const float>(scores.data(), scores.size()),
                        iou_threshold, kept);
                    for (const std::int64_t index : kept)
                        survivors.push_back(members[static_cast<std::size_t>(index)]);
                }
                std::sort(survivors.begin(), survivors.end());
                return survivors;
            }

            /** @brief Pools the views and suppresses overlaps within each class. */
            class SuppressionBoxMerger final : public BoxMerger
            {
                public:
                    /** @brief Stores the threshold and the limit of every merge. */
                    SuppressionBoxMerger(float iou_threshold,
                                         std::int64_t max_detections) noexcept
                        : iou_threshold_(iou_threshold), max_detections_(max_detections)
                    {

                    }

                    /** @brief Writes the surviving rows of @p views, highest score first. */
                    [[nodiscard]] Status merge(SushiRuntime::span<const std::vector<float>> views,
                                               std::vector<float>& merged) const noexcept override
                    {
                        SA_FAIL_IF(!(iou_threshold_ >= 0.0f && iou_threshold_ <= 1.0f) ||
                                       max_detections_ < 1,
                                   StatusCode::InvalidDescription,
                                   "suppression takes a threshold in [0, 1] and at least 1 row; "
                                   "got {} and {}",
                                   iou_threshold_, max_detections_);
                        SA_TRY(Detail::check_view_rows(views));

                        const std::vector<const float*> rows = Detail::list_view_rows(views, 0.0f);
                        std::vector<std::size_t> survivors =
                            suppress_classes(rows, iou_threshold_);
                        survivors.resize(std::min(survivors.size(),
                                                  static_cast<std::size_t>(max_detections_)));

                        std::vector<float> values;
                        values.reserve(survivors.size() * K_DETECTION_VALUES);
                        for (const std::size_t at : survivors)
                            values.insert(values.end(), rows[at], rows[at] + K_DETECTION_VALUES);
                        merged = std::move(values);
                        return Status();
                    }

                private:
                    /// @brief A box overlapping a better one of its class above this goes.
                    float iou_threshold_;

                    /// @brief Limit on the rows written.
                    std::int64_t max_detections_;
            };
        } // namespace

        std::unique_ptr<BoxMerger> make_fusion_box_merger(const WeightedBoxFusionOptions& options)
        {
            return std::make_unique<FusionBoxMerger>(options);
        }

        std::unique_ptr<BoxMerger> make_suppression_box_merger(float iou_threshold,
                                                               std::int64_t max_detections)
        {
            return std::make_unique<SuppressionBoxMerger>(iou_threshold, max_detections);
        }

    } // namespace Vision::Detect
} // namespace SushiAI
