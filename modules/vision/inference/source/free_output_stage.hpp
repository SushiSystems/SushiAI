/**************************************************************************/
/* free_output_stage.hpp                                                  */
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
 * @file free_output_stage.hpp
 * @brief Declares FreeOutputStage, the decode of an anchor-free head on the device.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#pragma once

#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/output_stage.hpp>

namespace SushiAI::Vision::Inference::Detail
{
    /**
     * @brief Traces the boxes of each level and the scores a selection reads.
     *
     * A one-to-one copy publishes the boxes, the best K_MAX_DETECTIONS rows of each image and
     * their class logits. Any other head publishes LabelledLevels, whose scores are logits.
     */
    class FreeOutputStage final : public Train::OutputStage
    {
        public:
            /** @brief Takes the `[H, W, C]` shape of one input sample. */
            explicit FreeOutputStage(const Shape& input) noexcept;

            /** @brief Traces the decode over the ports of the head. */
            [[nodiscard]] Result<NN::ModelOutputs> trace(
                const Graph::GraphBuilder& builder,
                const NN::ModelOutputs& published) const noexcept override;

        private:
            /// @brief The input sample the strides are derived from.
            Shape input_;
    };

} // namespace SushiAI::Vision::Inference::Detail
