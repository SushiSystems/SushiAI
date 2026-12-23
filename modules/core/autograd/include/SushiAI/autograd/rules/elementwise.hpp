/**************************************************************************/
/* elementwise.hpp                                                        */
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
 * @file elementwise.hpp
 * @brief Declares backward differentiation rules for elementwise operations.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <SushiAI/autograd/rule.hpp>

namespace SushiAI
{
    namespace Autograd
    {
        /** @brief Differentiates binary addition: d(a+b) = [dy, dy]. */
        void add_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates binary subtraction: d(a-b) = [dy, -dy]. */
        void sub_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates binary multiplication: d(a*b) = [dy*b, dy*a]. */
        void mul_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates scalar scaling: d(alpha*x) = alpha*dy. */
        void scale_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates elementwise exponential: d(exp x) = dy * exp(x). */
        void exp_backward(const GradientTape& tape) noexcept;
        /** @brief Propagates accumulation gradients to both operands. */
        void accumulate_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates division: d(a/b) = [dy/b, -(dy/b)*(a/b)]. */
        void div_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates the minimum: dy goes to a where a <= b, to b elsewhere. */
        void minimum_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates the maximum: dy goes to a where a >= b, to b elsewhere. */
        void maximum_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates the absolute value: d|x| = dy * sign(x), zero at x = 0. */
        void abs_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates the arctangent: d(atan x) = dy / (1 + x*x). */
        void atan_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates selection: dy goes to a where the condition holds, else to b. */
        void select_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates the square root: d(sqrt x) = dy / (2 * sqrt x). */
        void sqrt_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates the logarithm: d(log x) = dy / x. */
        void log_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates the power: d(x^e) = dy * e * x^(e - 1). */
        void pow_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates a type conversion: dy converted back to the operand's type. */
        void cast_backward(const GradientTape& tape) noexcept;
        /** @brief Differentiates scaling by a one-element value: [dy * s, sum(x * dy)]. */
        void dynamic_scale_backward(const GradientTape& tape) noexcept;

        /** @brief Holds backward rule entries for elementwise operations. */
        inline constexpr std::array<RuleEntry, 17> K_ELEMENTWISE_RULES = {{
            {Ops::K_ADD.id,        &add_backward},
            {Ops::K_SUB.id,        &sub_backward},
            {Ops::K_MUL.id,        &mul_backward},
            {Ops::K_SCALE.id,      &scale_backward},
            {Ops::K_EXP.id,        &exp_backward},
            {Ops::K_ACCUMULATE.id, &accumulate_backward},
            {Ops::K_DIV.id,        &div_backward},
            {Ops::K_MINIMUM.id,    &minimum_backward},
            {Ops::K_MAXIMUM.id,    &maximum_backward},
            {Ops::K_ABS.id,        &abs_backward},
            {Ops::K_ATAN.id,       &atan_backward},
            {Ops::K_SELECT.id,     &select_backward},
            {Ops::K_SQRT.id,       &sqrt_backward},
            {Ops::K_LOG.id,        &log_backward},
            {Ops::K_POW.id,        &pow_backward},
            {Ops::K_CAST.id,       &cast_backward},
            {Ops::K_DYNAMIC_SCALE.id, &dynamic_scale_backward},
        }};
    }
}
