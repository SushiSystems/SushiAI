/**************************************************************************/
/* residual_branch.hpp                                                    */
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
 * @file residual_branch.hpp
 * @brief Defines the mark a block puts on the unit that ends one of its residual branches.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/nn/module.hpp>
#include <SushiAI/vision/blocks/conv_norm.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace Detail
        {
            /**
             * @brief Marks the filters of @p unit as a residual projection and the scale of its
             *        normalisation as the last of the branch.
             * @pre No graph has declared the parameters of @p unit yet.
             */
            template<typename Convolution, typename Activation>
            void mark_branch_end(ConvNorm<Convolution, Activation>& unit) noexcept
            {
                unit.conv.weight_init = NN::ParameterInit::residual_projection();
                unit.bn.weight_init = NN::ParameterInit::residual_branch_scale();
            }

        } // namespace Detail
    } // namespace Vision::Blocks
} // namespace SushiAI
