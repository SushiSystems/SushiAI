/**************************************************************************/
/* box_merger_choice.hpp                                                  */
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
 * @file box_merger_choice.hpp
 * @brief Declares the box mergers: weighted box fusion and class-wise suppression.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <cstdint>
#include <memory>

#include <SushiAI/vision/detect/box_merger.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>
#include <SushiAI/vision/detect/weighted_box_fusion.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        /** @brief Returns the merger that runs fuse_weighted_boxes() with @p options. */
        [[nodiscard]] std::unique_ptr<BoxMerger> make_fusion_box_merger(
            const WeightedBoxFusionOptions& options = {});

        /**
         * @brief Returns the merger that pools the views and suppresses overlaps class by class.
         * @param max_detections Limit on the rows written; merge() refuses one below 1.
         */
        [[nodiscard]] std::unique_ptr<BoxMerger> make_suppression_box_merger(
            float iou_threshold, std::int64_t max_detections = K_MAX_DETECTIONS);

    } // namespace Vision::Detect
} // namespace SushiAI
