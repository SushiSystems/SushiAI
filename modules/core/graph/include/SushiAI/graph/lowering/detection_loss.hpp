/**************************************************************************/
/* detection_loss.hpp                                                     */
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
 * @file detection_loss.hpp
 * @brief Declares the lowering rows of the summed detection losses and their table.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <SushiAI/graph/lowering/rule.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Records the sum of the weighted logistic cross entropies of every logit. */
        [[nodiscard]] Status lower_logistic_loss(const LoweringContext& context) noexcept;

        /** @brief Records the gradient of LOGISTIC_LOSS by the logits. */
        [[nodiscard]] Status lower_logistic_loss_backward(const LoweringContext& context) noexcept;

        /** @brief Records the box sum and the distribution sum of one level, in one fold. */
        [[nodiscard]] Status lower_free_box_loss(const LoweringContext& context) noexcept;

        /** @brief Records the gradient of FREE_BOX_LOSS by the boxes, in one task. */
        [[nodiscard]] Status lower_free_box_loss_backward(const LoweringContext& context) noexcept;

        /** @brief Pairs each summed detection loss with the row that lowers it. */
        inline constexpr std::array<LoweringEntry, 4> K_DETECTION_LOSS_LOWERINGS = {{
            {Ops::K_LOGISTIC_LOSS.id, &lower_logistic_loss},
            {Ops::K_LOGISTIC_LOSS_BACKWARD.id, &lower_logistic_loss_backward},
            {Ops::K_FREE_BOX_LOSS.id, &lower_free_box_loss},
            {Ops::K_FREE_BOX_LOSS_BACKWARD.id, &lower_free_box_loss_backward},
        }};
    } // namespace Graph
} // namespace SushiAI
