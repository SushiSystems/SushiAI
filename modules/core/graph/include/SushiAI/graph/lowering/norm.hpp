/**************************************************************************/
/* norm.hpp                                                               */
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
 * @file norm.hpp
 * @brief Declares the lowering rows of the normalization operations and their table.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <SushiAI/graph/lowering/rule.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Records 2D batch normalization and the three batch statistics it saves. */
        [[nodiscard]] Status lower_batchnorm2d(const LoweringContext& context) noexcept;

        /** @brief Records the gradients of 2D batch normalization for x, gamma and beta. */
        [[nodiscard]] Status lower_batchnorm2d_backward(const LoweringContext& context) noexcept;

        /** @brief Records a batch normalization whose store applies a SiLU. */
        [[nodiscard]] Status lower_batchnorm2d_silu(const LoweringContext& context) noexcept;

        /** @brief Records a batch normalization whose store applies a Mish. */
        [[nodiscard]] Status lower_batchnorm2d_mish(const LoweringContext& context) noexcept;

        /** @brief Records a batch normalization whose store applies a leaky ReLU. */
        [[nodiscard]] Status lower_batchnorm2d_leaky_relu(const LoweringContext& context) noexcept;

        /** @brief Records the gradients of a batch normalization behind a SiLU. */
        [[nodiscard]] Status lower_batchnorm2d_silu_backward(
            const LoweringContext& context) noexcept;

        /** @brief Records the gradients of a batch normalization behind a Mish. */
        [[nodiscard]] Status lower_batchnorm2d_mish_backward(
            const LoweringContext& context) noexcept;

        /** @brief Records the gradients of a batch normalization behind a leaky ReLU. */
        [[nodiscard]] Status lower_batchnorm2d_leaky_relu_backward(
            const LoweringContext& context) noexcept;

        /** @brief Records a per-channel scale and shift of an NHWC operand. */
        [[nodiscard]] Status lower_channel_affine(const LoweringContext& context) noexcept;

        /** @brief Records the fold of saved statistics into one per-channel scale and shift. */
        [[nodiscard]] Status lower_batchnorm_fold(const LoweringContext& context) noexcept;

        /** @brief Records layer normalization and the two row statistics it saves. */
        [[nodiscard]] Status lower_layer_norm(const LoweringContext& context) noexcept;

        /** @brief Records the gradients of layer normalization for x, gamma and beta. */
        [[nodiscard]] Status lower_layer_norm_backward(const LoweringContext& context) noexcept;

        /** @brief Pairs each normalization operation with the row that lowers it. */
        inline constexpr std::array<LoweringEntry, 12> K_NORM_LOWERINGS = {{
            {Ops::K_BATCHNORM2D.id, &lower_batchnorm2d},
            {Ops::K_BATCHNORM2D_BACKWARD.id, &lower_batchnorm2d_backward},
            {Ops::K_BATCHNORM2D_SILU.id, &lower_batchnorm2d_silu},
            {Ops::K_BATCHNORM2D_MISH.id, &lower_batchnorm2d_mish},
            {Ops::K_BATCHNORM2D_LEAKY_RELU.id, &lower_batchnorm2d_leaky_relu},
            {Ops::K_BATCHNORM2D_SILU_BACKWARD.id, &lower_batchnorm2d_silu_backward},
            {Ops::K_BATCHNORM2D_MISH_BACKWARD.id, &lower_batchnorm2d_mish_backward},
            {Ops::K_BATCHNORM2D_LEAKY_RELU_BACKWARD.id, &lower_batchnorm2d_leaky_relu_backward},
            {Ops::K_CHANNEL_AFFINE.id, &lower_channel_affine},
            {Ops::K_BATCHNORM_FOLD.id, &lower_batchnorm_fold},
            {Ops::K_LAYER_NORM.id, &lower_layer_norm},
            {Ops::K_LAYER_NORM_BACKWARD.id, &lower_layer_norm_backward},
        }};
    } // namespace Graph
} // namespace SushiAI
