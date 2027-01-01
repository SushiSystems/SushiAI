/**************************************************************************/
/* labelled_levels.hpp                                                    */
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
 * @file labelled_levels.hpp
 * @brief Declares LabelledLevels, the decoded levels of a head whose rows carry one class each.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/vision/detect/labelled_boxes.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>

namespace SushiAI::Vision::Inference::Detail
{
    /** @brief Names the values of one decoded level in the graph that decodes it. */
    struct LabelledLevelValues
    {
        Graph::ValueID boxes = Graph::K_NO_VALUE; /**< `[R, 4]` boxes in pixels. */
        Graph::ValueID best = Graph::K_NO_VALUE;  /**< `[R]` largest score of each row. */
        Graph::ValueID label = Graph::K_NO_VALUE; /**< INT64 `[R]` class of that score. */
    };

    /** @brief Publishes and reads the levels of a head that keeps the best class of a row. */
    class LabelledLevels final
    {
        public:
            /** @brief Adds the values of level @p level to @p outputs. */
            [[nodiscard]] static Status publish(NN::ModelOutputs& outputs, std::size_t level,
                                                const LabelledLevelValues& values);

            /**
             * @brief Binds every level of @p outputs, for batches of @p batch images.
             * @return InvalidDescription when there is none or a level does not hold whole images.
             */
            [[nodiscard]] Status bind(SushiRuntime::span<const NN::ModelOutputs::Entry> outputs,
                                      const Train::EvaluationStep& step, std::int64_t batch,
                                      HostReadback& readback);

            /** @brief Returns InvalidDescription naming the first box or score not finite. */
            [[nodiscard]] Status check_finite() const;

            /** @brief Writes the rows whose best score exceeds @p floor, image by image. */
            void collect(float floor, Detect::LabelledBoxes& rows) const;

            /** @brief Returns the number of bound levels. */
            [[nodiscard]] std::size_t size() const noexcept;

            /** @brief Returns the rows of one image over every level. */
            [[nodiscard]] std::size_t rows_per_image() const noexcept;

        private:
            /** @brief Views the host copies of one level. */
            struct Level
            {
                SushiRuntime::span<const float> boxes;        /**< `[B * cells, 4]`. */
                SushiRuntime::span<const float> best;         /**< `[B * cells]`. */
                SushiRuntime::span<const std::int64_t> label; /**< `[B * cells]`. */
                std::size_t cells = 0;                        /**< Rows of one image. */
            };

            /// @brief The images of a batch.
            std::size_t batch_ = 0;

            /// @brief The levels, finest first.
            std::vector<Level> levels_;
    };

} // namespace SushiAI::Vision::Inference::Detail
