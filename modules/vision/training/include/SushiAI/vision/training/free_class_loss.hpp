/**************************************************************************/
/* free_class_loss.hpp                                                    */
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
 * @file free_class_loss.hpp
 * @brief Declares the class term the anchor-free detection loss emits for each level.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Emits the class terms of one level of the anchor-free detection loss. */
    class FreeClassLoss
    {
        public:
            virtual ~FreeClassLoss() = default;

            /** @brief Returns whether emit() reads the IoU of each predicted and target box. */
            [[nodiscard]] virtual bool reads_quality() const noexcept = 0;

            /**
             * @brief Emits the `[B, H, W, C]` terms of @p logits.
             * @param target_scores `[B, H, W, C]` task-aligned targets, above 0 only in the
             *        class of a positive anchor.
             * @param quality `[B, H, W]` IoU with no gradient; K_NO_VALUE when
             *        reads_quality() is false.
             */
            [[nodiscard]] virtual Graph::Traced emit(const Graph::GraphBuilder& builder,
                                                     const Graph::Graph& graph,
                                                     Graph::ValueID logits,
                                                     Graph::ValueID target_scores,
                                                     Graph::ValueID quality) const noexcept = 0;

            /**
             * @brief Emits the `[1]` sum of the terms of emit(), each times its weight.
             * @param weights `[B, H, W, C]`; K_NO_VALUE for a weight of 1.
             */
            [[nodiscard]] virtual Graph::Traced emit_sum(const Graph::GraphBuilder& builder,
                                                         const Graph::Graph& graph,
                                                         Graph::ValueID logits,
                                                         Graph::ValueID target_scores,
                                                         Graph::ValueID quality,
                                                         Graph::ValueID weights) const noexcept;
    };

} // namespace SushiAI::Vision::Training
