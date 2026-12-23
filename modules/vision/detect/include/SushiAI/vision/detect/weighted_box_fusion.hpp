/**************************************************************************/
/* weighted_box_fusion.hpp                                                */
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
 * @file weighted_box_fusion.hpp
 * @brief Declares the fusion of the detections of several views of one image.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        /** @brief Holds the settings of one fusion. */
        struct WeightedBoxFusionOptions
        {
            float iou_threshold = 0.55f;  /**< A box joins a cluster of its class above it. */
            float score_threshold = 0.0f; /**< A box must score above it to take part. */
            std::int64_t max_detections = K_MAX_DETECTIONS; /**< Limit on rows written. */
        };

        /**
         * @brief Fuses the `[n, 6]` detections of several views, class by class (Solovyev et
         *        al., 2021); one view has nothing to fuse and is returned by score.
         * @param views One array per view, all in the same coordinates.
         * @param fused Receives `[m, 6]`, highest score first; replaced.
         * @return InvalidDescription for torn rows, thresholds outside [0, 1] or a limit below 1.
         */
        [[nodiscard]] Status fuse_weighted_boxes(
            SushiRuntime::span<const std::vector<float>> views,
            const WeightedBoxFusionOptions& options, std::vector<float>& fused) noexcept;

    } // namespace Vision::Detect
} // namespace SushiAI
