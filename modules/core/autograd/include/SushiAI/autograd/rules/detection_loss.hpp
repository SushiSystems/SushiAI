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
 * @brief Declares the backward rules of the summed detection losses.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <SushiAI/autograd/rule.hpp>

namespace SushiAI
{
    namespace Autograd
    {
        /**
         * @brief Differentiates LOGISTIC_LOSS by its logits.
         *
         * A target or a weight on a gradient path is refused: the rule has no gradient for it.
         */
        void logistic_loss_backward(const GradientTape& tape) noexcept;

        /**
         * @brief Differentiates FREE_BOX_LOSS by its boxes, both sums in one node.
         *
         * Any other operand on a gradient path is refused: the rule has no gradient for it.
         */
        void free_box_loss_backward(const GradientTape& tape) noexcept;

        /** @brief Pairs each summed detection loss with its rule. */
        inline constexpr std::array<RuleEntry, 2> K_DETECTION_LOSS_RULES = {{
            {Ops::K_LOGISTIC_LOSS.id, &logistic_loss_backward},
            {Ops::K_FREE_BOX_LOSS.id, &free_box_loss_backward},
        }};
    } // namespace Autograd
} // namespace SushiAI
