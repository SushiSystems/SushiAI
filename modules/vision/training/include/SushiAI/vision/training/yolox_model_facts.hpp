/**************************************************************************/
/* yolox_model_facts.hpp                                                  */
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
 * @file yolox_model_facts.hpp
 * @brief Declares what the traced outputs of a YOLOX model state about its head.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/vision/detect/yolox/yolox_layout.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Holds the published names of the three outputs of one level. */
    struct YoloxLevelPorts
    {
        std::string classes;    /**< One logit per class. */
        std::string boxes;      /**< Offsets x and y, then log width and height. */
        std::string objectness; /**< One logit. */
    };

    /** @brief Holds what a YOLOX model's traced outputs state. */
    struct YoloxModelFacts
    {
        std::vector<Detect::Yolox::YoloxGrid> levels; /**< One grid per level, finest first. */
        std::vector<YoloxLevelPorts> ports;           /**< The ports of each level. */
        std::int64_t classes = 0;                     /**< Class logits per cell. */

        /** @brief Returns the cells of every level together, A. */
        [[nodiscard]] std::int64_t cells() const noexcept
        {
            std::int64_t total = 0;
            for (const Detect::Yolox::YoloxGrid& level : levels)
                total += level.height * level.width;
            return total;
        }
    };

    /**
     * @brief Derives the levels, ports, strides and classes of a traced YOLOX model.
     * @param input_sample The [H, W, C] shape of one input sample.
     * @param outputs The published outputs; the head's ports under yolox_port_name().
     * @return The facts, or InvalidDescription naming the output or the level that does not
     *         fit: no level 0, a missing port, a rank other than 4, or what
     *         derive_yolox_layout() refuses.
     */
    [[nodiscard]] Result<YoloxModelFacts> derive_yolox_model_facts(
        const Shape& input_sample, const std::vector<Train::OutputShape>& outputs) noexcept;

} // namespace SushiAI::Vision::Training
