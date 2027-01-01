/**************************************************************************/
/* convolution.hpp                                                        */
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
 * @file convolution.hpp
 * @brief Declares the rows that lower the fused convolutions, and their table.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <SushiAI/graph/lowering/rule.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Records a convolution over an NHWC image with an optional bias. */
        [[nodiscard]] Status lower_convolution(const LoweringContext& context) noexcept;

        /** @brief Records a convolution with an optional bias and a SiLU. */
        [[nodiscard]] Status lower_convolution_silu(const LoweringContext& context) noexcept;

        /** @brief Records a convolution with an optional bias and a Mish. */
        [[nodiscard]] Status lower_convolution_mish(const LoweringContext& context) noexcept;

        /** @brief Records a convolution with an optional bias and a leaky ReLU. */
        [[nodiscard]] Status lower_convolution_leaky_relu(const LoweringContext& context) noexcept;

        /** @brief Records the gradient of a convolution's input. */
        [[nodiscard]] Status lower_convolution_backward_input(
            const LoweringContext& context) noexcept;

        /** @brief Records the gradient of a convolution's filters. */
        [[nodiscard]] Status lower_convolution_backward_weight(
            const LoweringContext& context) noexcept;

        /** @brief Pairs each fused convolution with the row that lowers it. */
        inline constexpr std::array<LoweringEntry, 6> K_CONVOLUTION_LOWERINGS = {{
            {Ops::K_CONVOLUTION.id, &lower_convolution},
            {Ops::K_CONVOLUTION_SILU.id, &lower_convolution_silu},
            {Ops::K_CONVOLUTION_MISH.id, &lower_convolution_mish},
            {Ops::K_CONVOLUTION_LEAKY_RELU.id, &lower_convolution_leaky_relu},
            {Ops::K_CONVOLUTION_BACKWARD_INPUT.id, &lower_convolution_backward_input},
            {Ops::K_CONVOLUTION_BACKWARD_WEIGHT.id, &lower_convolution_backward_weight},
        }};
    } // namespace Graph
} // namespace SushiAI
