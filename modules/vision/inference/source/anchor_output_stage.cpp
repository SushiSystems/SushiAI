/**************************************************************************/
/* anchor_output_stage.cpp                                                */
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
 * @file anchor_output_stage.cpp
 * @brief Implements AnchorOutputStage.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#include "anchor_output_stage.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <SushiAI/vision/detect/anchor/head_options.hpp>

#include "decoded_outputs.hpp"

namespace SushiAI::Vision::Inference::Detail
{
    namespace
    {
        /** @brief Returns the coding the graph gives the entries of a head of @p options. */
        [[nodiscard]] Graph::AnchorCoding coding_of(const Detect::Anchor::HeadOptions& options)
        {
            if (options.coding == Detect::Anchor::HeadCoding::Activated)
                return Graph::AnchorCoding::Activated;

            return options.size == Detect::Anchor::SizeForm::SquaredSigmoid
                       ? Graph::AnchorCoding::SquaredLogistic
                       : Graph::AnchorCoding::Logistic;
        }
    } // namespace

    AnchorOutputStage::AnchorOutputStage(Detect::Anchor::AnchorTask task,
                                         const Shape& input) noexcept
        : task_(std::move(task)), input_(input)
    {

    }

    Result<NN::ModelOutputs> AnchorOutputStage::trace(
        const Graph::GraphBuilder& builder, const NN::ModelOutputs& published) const noexcept
    {
        NN::ModelOutputs decoded;
        for (std::size_t k = 0; k < task_.heads.size(); ++k)
        {
            const Detect::Anchor::AnchorTaskHead& head = task_.heads[k];
            SA_TRY_ASSIGN(const Graph::ValueID values, published.at(head.output));

            // The description is copied; each slot traced below grows the value table.
            const Shape shape = builder.graph().value(values).shape;
            const std::int64_t channels = Detect::Anchor::count_head_channels(
                head.options, task_.layout, static_cast<std::int64_t>(k));
            SA_FAIL_IF(shape.rank() != 4 || shape[3] != channels, StatusCode::InvalidDescription,
                       "anchor head {} output '{}' is {}; expected [B, H, W, {}]", k, head.output,
                       shape.to_string(), channels);

            const auto height = static_cast<double>(input_[0]);
            const auto width = static_cast<double>(input_[1]);
            const std::vector<std::int64_t>& anchors = task_.layout.head_anchors[k];
            for (std::size_t slot = 0; slot < anchors.size(); ++slot)
            {
                const Detect::Anchor::AnchorSize& anchor =
                    task_.layout.anchors[static_cast<std::size_t>(anchors[slot])];
                Graph::AnchorSlot placed;
                placed.slot = static_cast<std::int64_t>(slot);
                placed.coding = coding_of(head.options);
                placed.scale_xy = static_cast<double>(head.options.scale_xy);
                placed.stride_x = width / static_cast<double>(shape[2]);
                placed.stride_y = height / static_cast<double>(shape[1]);
                placed.anchor_width = static_cast<double>(anchor.width) * width;
                placed.anchor_height = static_cast<double>(anchor.height) * height;

                SA_TRY_ASSIGN(const Graph::AnchorDetections found,
                              builder.anchor_decode(values, task_.num_classes, placed));
                SA_TRY(decoded.add(decoded_name(head.output, slot, K_DECODED_BOXES), found.boxes));
                SA_TRY(
                    decoded.add(decoded_name(head.output, slot, K_DECODED_SCORES), found.scores));
                SA_TRY(decoded.add(decoded_name(head.output, slot, K_DECODED_BEST), found.best));
            }
        }
        return std::move(decoded);
    }

} // namespace SushiAI::Vision::Inference::Detail
