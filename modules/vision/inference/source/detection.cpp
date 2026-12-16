/**************************************************************************/
/* detection.cpp                                                          */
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
 * @file detection.cpp
 * @brief Implements source-pixel mapping and validity filtering for Detection records.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/detection.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace SushiAI::Vision::Inference
{
    void map_and_filter_detections(SushiRuntime::span<const float> raw_rows,
                                   const Imaging::FitTransform& transform, float score_threshold,
                                   std::int64_t max_detections,
                                   std::vector<Detection>& out) noexcept
    {
        out.clear();
        const std::size_t count = raw_rows.size() / Detect::K_DETECTION_VALUES;
        const std::int64_t limit =
            max_detections > 0 ? max_detections : Detect::K_MAX_DETECTIONS;

        for (std::size_t i = 0; i < count; ++i)
        {
            if (static_cast<std::int64_t>(out.size()) >= limit)
                break;

            const float* const row = raw_rows.data() + i * Detect::K_DETECTION_VALUES;
            const float score = row[Detect::K_DETECTION_SCORE];
            const float raw_class = row[Detect::K_DETECTION_CLASS];
            if (!std::isfinite(row[0]) || !std::isfinite(row[1]) || !std::isfinite(row[2]) ||
                !std::isfinite(row[3]) || !std::isfinite(score) || !std::isfinite(raw_class))
                continue;

            if (score <= score_threshold)
                continue;

            const auto class_id = static_cast<std::int32_t>(raw_class);
            if (class_id < 0)
                continue;

            const Imaging::PixelBox fitted{row[0], row[1], row[2], row[3]};
            const Imaging::PixelBox mapped = Imaging::box_in_source(transform, fitted);
            if (!(mapped.x2 > mapped.x1) || !(mapped.y2 > mapped.y1))
                continue;

            const float clamped_score = std::clamp(score, 0.0f, 1.0f);
            out.push_back(Detection{mapped.x1, mapped.y1, mapped.x2, mapped.y2, clamped_score,
                                    class_id});
        }
    }

} // namespace SushiAI::Vision::Inference
