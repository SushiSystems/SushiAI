/**************************************************************************/
/* detection.hpp                                                          */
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
 * @file detection.hpp
 * @brief Declares Detection, DetectOptions and source-pixel post-filtering helpers.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/vision/detect/detection_row.hpp>
#include <SushiAI/vision/detect/detections_nms.hpp>
#include <SushiAI/vision/imaging/fit_transform.hpp>

namespace SushiAI::Vision::Inference
{
    /** @brief Holds one detected object in clipped source-frame pixel coordinates. */
    struct Detection
    {
        float x1 = 0.0f;           /**< Left edge in source pixels. */
        float y1 = 0.0f;           /**< Top edge in source pixels. */
        float x2 = 0.0f;           /**< Right edge in source pixels. */
        float y2 = 0.0f;           /**< Bottom edge in source pixels. */
        float score = 0.0f;        /**< Finite confidence in [0, 1]. */
        std::int32_t class_id = 0; /**< Non-negative class index. */
    };

    /** @brief Holds per-call threshold, suppression and cap overrides for detection decoding. */
    struct DetectOptions
    {
        /** @brief Minimum confidence to keep; empty uses the model task default. */
        std::optional<float> score_threshold;

        /** @brief Suppression threshold; empty uses the model task default. */
        std::optional<float> suppression_threshold;

        /** @brief Pre-NMS score floor; empty uses score_threshold (or task default). */
        std::optional<float> confidence_floor;

        /** @brief Class-aware or class-agnostic suppression; empty keeps decoder default. */
        std::optional<Detect::ClassMode> class_mode;

        /** @brief Maximum detections returned per image; <= 0 uses K_MAX_DETECTIONS. */
        std::int64_t max_detections = Detect::K_MAX_DETECTIONS;
    };

    /**
     * @brief Maps raw `[n, 6]` fitted-space rows into clipped source-frame Detection records.
     *
     * Discards rows with non-finite values, scores at or below @p score_threshold, negative class
     * indices, or non-positive area after clipping to the source image bounds, and caps output at
     * @p max_detections in descending score order.
     */
    void map_and_filter_detections(SushiRuntime::span<const float> raw_rows,
                                   const Imaging::FitTransform& transform, float score_threshold,
                                   std::int64_t max_detections,
                                   std::vector<Detection>& out) noexcept;

} // namespace SushiAI::Vision::Inference
