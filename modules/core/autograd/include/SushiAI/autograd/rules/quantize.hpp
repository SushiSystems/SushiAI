/**************************************************************************/
/* quantize.hpp                                                           */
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
 * @file quantize.hpp
 * @brief Declares the backward rule of the fake quantisation.
 * @author Mustafa Garip
 */

#pragma once

#include <array>

#include <SushiAI/autograd/rule.hpp>
#include <SushiAI/ops/ops.hpp>

namespace SushiAI
{
    namespace Autograd
    {
        /**
         * @brief Passes the gradient where the grid does not clamp, and sums each scale's
         *        learned step size gradient.
         */
        void fake_quantize_backward(const GradientTape& tape) noexcept;

        /** @brief Pairs the fake quantisation with its backward rule. */
        inline constexpr std::array<RuleEntry, 1> K_QUANTIZE_RULES = {{
            {Ops::K_FAKE_QUANTIZE.id, &fake_quantize_backward},
        }};
    } // namespace Autograd
} // namespace SushiAI
