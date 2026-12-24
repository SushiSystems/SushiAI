/**************************************************************************/
/* detection_truth_check.cpp                                              */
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

/**
 * @file detection_truth_check.cpp
 * @brief Implements the checks of a ground truth that both detection training steps run.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/detection_truth_check.hpp>

#include <cstddef>

#include <SushiAI/vision/detect/float_order.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Holds the box values of one truth row. */
        constexpr std::size_t K_BOX_VALUES = 4;
    } // namespace

    Status check_truth_layout(const Detect::GroundTruthBatch& truth, std::int64_t batch,
                              std::string_view declared_for) noexcept
    {
        SA_FAIL_IF(truth.batch != batch, StatusCode::Incompatible,
                   "The truth holds {} images, but the {} a batch of {}", truth.batch,
                   declared_for, batch);
        SA_FAIL_IF(truth.max_boxes < 0, StatusCode::Incompatible,
                   "The truth holds {} rows per image; the count cannot be negative",
                   truth.max_boxes);

        const std::size_t rows = static_cast<std::size_t>(batch * truth.max_boxes);
        SA_FAIL_IF(truth.labels.size() != rows || truth.valid.size() != rows
                       || truth.boxes.size() != rows * K_BOX_VALUES,
                   StatusCode::Incompatible,
                   "A truth of {} images and {} rows per image needs {} labels, {} flags and {} "
                   "box values; it holds {}, {} and {}",
                   batch, truth.max_boxes, rows, rows, rows * K_BOX_VALUES, truth.labels.size(),
                   truth.valid.size(), truth.boxes.size());

        return Status();
    }

    Status check_truth_weights(const Detect::GroundTruthBatch& truth,
                               bool reads_weights) noexcept
    {
        SA_FAIL_IF(!reads_weights && !truth.weights.empty(), StatusCode::InvalidDescription,
                   "The truth holds {} image weights, but the loss does not read "
                   "'sample_weight'",
                   truth.weights.size());
        SA_FAIL_IF(!truth.weights.empty() &&
                       truth.weights.size() != static_cast<std::size_t>(truth.batch),
                   StatusCode::Incompatible, "A truth of {} images holds {} image weights",
                   truth.batch, truth.weights.size());

        return Status();
    }

    Status check_truth_labels(const Detect::GroundTruthBatch& truth, std::int64_t classes,
                              std::string_view holder) noexcept
    {
        for (std::size_t row = 0; row < truth.valid.size(); ++row)
        {
            SA_FAIL_IF(truth.valid[row] != 0 && (truth.labels[row] < 0
                                                 || truth.labels[row] >= classes),
                       StatusCode::InvalidDescription,
                       "Truth row {} has the label {}, but {} has {} classes", row,
                       truth.labels[row], holder, classes);
        }

        return Status();
    }

    Status check_truth_finite(const Detect::GroundTruthBatch& truth) noexcept
    {
        for (std::size_t slot = 0; slot < truth.valid.size(); ++slot)
        {
            if (truth.valid[slot] == 0)
                continue;

            const SushiRuntime::span<const float> box(truth.boxes.data() + slot * K_BOX_VALUES,
                                                      K_BOX_VALUES);
            const std::int64_t bad = Detect::first_non_finite(box);
            SA_FAIL_IF(bad >= 0, StatusCode::InvalidDescription,
                       "truth slot {} has the box value {} at {}; it must be finite", slot,
                       box[static_cast<std::size_t>(bad)], bad);
        }

        return Status();
    }

} // namespace SushiAI::Vision::Training
