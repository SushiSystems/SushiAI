/**************************************************************************/
/* anchor_output_stage.hpp                                                */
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
 * @file anchor_output_stage.hpp
 * @brief Declares AnchorOutputStage, the decode of anchored heads on the device.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#pragma once

#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/output_stage.hpp>
#include <SushiAI/vision/detect/anchor/anchor_task.hpp>

namespace SushiAI::Vision::Inference::Detail
{
    /**
     * @brief Traces the boxes, the scores and the best score of each anchor slot of each head,
     *        published as decoded_name(head output, slot, part).
     */
    class AnchorOutputStage final : public Train::OutputStage
    {
        public:
            /**
             * @brief Takes the task of the model and the `[H, W, C]` shape of one input sample.
             * @pre Every head of @p task passes Detect::Anchor::validate_head.
             */
            AnchorOutputStage(Detect::Anchor::AnchorTask task, const Shape& input) noexcept;

            /** @brief Traces the decode over the heads the task names. */
            [[nodiscard]] Result<NN::ModelOutputs> trace(
                const Graph::GraphBuilder& builder,
                const NN::ModelOutputs& published) const noexcept override;

        private:
            /// @brief The heads, their anchors and their codings.
            Detect::Anchor::AnchorTask task_;

            /// @brief The input sample whose pixels the boxes are measured in.
            Shape input_;
    };

} // namespace SushiAI::Vision::Inference::Detail
