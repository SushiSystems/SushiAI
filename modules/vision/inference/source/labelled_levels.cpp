/**************************************************************************/
/* labelled_levels.cpp                                                    */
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
 * @file labelled_levels.cpp
 * @brief Implements LabelledLevels.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#include "labelled_levels.hpp"

#include <string>
#include <utility>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/float_order.hpp>

#include "decoded_outputs.hpp"

namespace SushiAI::Vision::Inference::Detail
{
    namespace
    {
        /** @brief Returns whether @p outputs holds an output named @p name. */
        [[nodiscard]] bool publishes(SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                     const std::string& name)
        {
            for (const NN::ModelOutputs::Entry& output : outputs)
            {
                if (output.first == name)
                    return true;
            }
            return false;
        }
    } // namespace

    Status LabelledLevels::publish(NN::ModelOutputs& outputs, std::size_t level,
                                   const LabelledLevelValues& values)
    {
        SA_TRY(outputs.add(decoded_name(K_DECODED_LEVEL, level, K_DECODED_BOXES), values.boxes));
        SA_TRY(outputs.add(decoded_name(K_DECODED_LEVEL, level, K_DECODED_BEST), values.best));
        return outputs.add(decoded_name(K_DECODED_LEVEL, level, K_DECODED_LABEL), values.label);
    }

    Status LabelledLevels::bind(SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                const Train::EvaluationStep& step, std::int64_t batch,
                                HostReadback& readback)
    {
        std::vector<Level> levels;
        const auto images = static_cast<std::size_t>(batch);
        for (std::size_t k = 0;
             publishes(outputs, decoded_name(K_DECODED_LEVEL, k, K_DECODED_BOXES)); ++k)
        {
            Level level;
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const boxes,
                          step.output(decoded_name(K_DECODED_LEVEL, k, K_DECODED_BOXES)));
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const best,
                          step.output(decoded_name(K_DECODED_LEVEL, k, K_DECODED_BEST)));
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const label,
                          step.output(decoded_name(K_DECODED_LEVEL, k, K_DECODED_LABEL)));
            SA_TRY_ASSIGN(level.boxes, readback.bind(*boxes));
            SA_TRY_ASSIGN(level.best, readback.bind(*best));
            SA_TRY_ASSIGN(level.label, readback.bind_indices(*label));

            SA_FAIL_IF(level.best.size() % images != 0, StatusCode::InvalidDescription,
                       "level {} decodes {} rows, which are no {} whole images", k,
                       level.best.size(), batch);
            level.cells = level.best.size() / images;
            levels.push_back(level);
        }
        SA_FAIL_IF(levels.empty(), StatusCode::InvalidDescription,
                   "the step publishes no decoded level; trace it with the decoder's output stage");

        batch_ = images;
        levels_ = std::move(levels);
        return Status();
    }

    Status LabelledLevels::check_finite() const
    {
        for (std::size_t k = 0; k < levels_.size(); ++k)
        {
            const std::int64_t bad_box = Detect::first_non_finite(levels_[k].boxes);
            const std::int64_t bad_score = Detect::first_non_finite(levels_[k].best);
            SA_FAIL_IF(bad_box >= 0 || bad_score >= 0, StatusCode::InvalidDescription,
                       "level {} {} {} is not finite; every output must be finite", k,
                       bad_box >= 0 ? "box value" : "score",
                       bad_box >= 0 ? bad_box : bad_score);
        }
        return Status();
    }

    void LabelledLevels::collect(float floor, Detect::LabelledBoxes& rows) const
    {
        rows.counts.assign(batch_, 0);
        rows.boxes.clear();
        rows.scores.clear();
        rows.classes.clear();

        for (std::size_t image = 0; image < batch_; ++image)
        {
            const std::size_t before = rows.scores.size();
            for (const Level& level : levels_)
            {
                const std::size_t first = image * level.cells;
                for (std::size_t row = first; row < first + level.cells; ++row)
                {
                    if (!(level.best[row] > floor))
                        continue;

                    const float* const box = level.boxes.data() + row * Detect::K_BOX_VALUES;
                    rows.boxes.insert(rows.boxes.end(), box, box + Detect::K_BOX_VALUES);
                    rows.scores.push_back(level.best[row]);
                    rows.classes.push_back(level.label[row]);
                }
            }
            rows.counts[image] = static_cast<std::int64_t>(rows.scores.size() - before);
        }
    }

    std::size_t LabelledLevels::size() const noexcept
    {
        return levels_.size();
    }

    std::size_t LabelledLevels::rows_per_image() const noexcept
    {
        std::size_t rows = 0;
        for (const Level& level : levels_)
            rows += level.cells;
        return rows;
    }

} // namespace SushiAI::Vision::Inference::Detail
