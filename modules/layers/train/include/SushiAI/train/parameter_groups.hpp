/**************************************************************************/
/* parameter_groups.hpp                                                   */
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
 * @file parameter_groups.hpp
 * @brief Defines which parameters an optimizer's weight decay applies to, by their role.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/nn/module.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Reports whether weight decay applies to a parameter of @p role.
         * @return True for a weight; false for a bias, a normalisation scale and an
         *         embedding table. An optimizer's decay_all option overrides a false.
         */
        [[nodiscard]] constexpr bool takes_weight_decay(NN::ParameterRole role) noexcept
        {
            return role == NN::ParameterRole::Weight;
        }

        /**
         * @brief Returns the factor on the weight decay of a run whose update reads
         *        @p samples_per_update samples, stated for @p nominal_batch_size of them.
         * @pre @p nominal_batch_size is positive.
         */
        [[nodiscard]] constexpr double nominal_decay_scale(
            std::int64_t samples_per_update, std::int64_t nominal_batch_size) noexcept
        {
            return static_cast<double>(samples_per_update)
                / static_cast<double>(nominal_batch_size);
        }

        /**
         * @brief Returns the axis of a parameter's layer shape that counts its output units.
         * @param rank The rank of the layer shape.
         * @return The last axis for a depthwise kernel, whose shape is [kh, kw, C], and the
         *         first axis for every other layout.
         */
        [[nodiscard]] constexpr std::int32_t unit_axis_of(NN::StateLayout layout,
                                                          std::int32_t rank) noexcept
        {
            return layout == NN::StateLayout::DepthwiseKernelLast && rank > 0 ? rank - 1 : 0;
        }

    } // namespace Train
} // namespace SushiAI
