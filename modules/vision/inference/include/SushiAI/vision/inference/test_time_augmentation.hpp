/**************************************************************************/
/* test_time_augmentation.hpp                                             */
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
 * @file test_time_augmentation.hpp
 * @brief Declares the detection and the scoring of images over their augmented views.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/box_merger.hpp>
#include <SushiAI/vision/inference/tta_config.hpp>
#include <SushiAI/vision/inference/view_detector.hpp>
#include <SushiAI/vision/inference/view_scorer.hpp>
#include <SushiAI/vision/inference/view_transform.hpp>

namespace SushiAI
{
    namespace Vision::Inference
    {
        /** @brief States how the logits of a view become probabilities before the average. */
        enum class ScoreActivation : std::uint8_t
        {
            Softmax, /**< One class per position: softmax over the classes. */
            Sigmoid, /**< Independent classes: each through the logistic function. */
            None,    /**< The model already publishes probabilities. */
        };

        /**
         * @brief Detects in every view of @p images and merges the boxes of each image.
         * @param detectors One per scale of @p config, in its order.
         * @param rows Receives one `[n, 6]` list per image, in pixels of the images.
         * @return InvalidDescription when the detectors do not match the scales, or the failure
         *         of the config, of a view, of a detector or of the merger.
         */
        [[nodiscard]] Status detect_with_views(
            const TTAConfig& config, const ImageBatch& images,
            SushiRuntime::span<const std::unique_ptr<ViewDetector>> detectors,
            const Detect::BoxMerger& merger, std::vector<std::vector<float>>& rows) noexcept;

        /**
         * @brief Scores every view of @p images and averages the probabilities of each position.
         * @param scorers One per scale of @p config, in its order, all of the same classes.
         * @param map The map the views are resized to; 1 by 1 for a classifier.
         * @param probabilities Receives [images, map height, map width, classes].
         * @return InvalidDescription when the scorers do not match, or the failure of the
         *         config, of a view or of a scorer.
         */
        [[nodiscard]] Status score_with_views(
            const TTAConfig& config, const ImageBatch& images,
            SushiRuntime::span<const std::unique_ptr<ViewScorer>> scorers,
            ScoreActivation activation, Imaging::ImageSize map,
            std::vector<float>& probabilities) noexcept;

    } // namespace Vision::Inference
} // namespace SushiAI
