/**************************************************************************/
/* unlowered.hpp                                                          */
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
 * @file unlowered.hpp
 * @brief Declares the list of operations that have no lowering row.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <SushiAI/ops/ops.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /**
         * @brief Lists the sub-tasks a node records beside the task of its own identity.
         *
         * An operation a step recorder records is not listed: @c Ops::step_op declares it.
         */
        inline constexpr std::array<OpID, 3> K_UNLOWERED = {{
            Ops::K_BATCHNORM_UPDATE_STATS.id,
            Ops::K_LAYER_NORM_DEVIATION.id,
            Ops::K_LAYER_NORM_APPLY.id,
        }};

    } // namespace Graph
} // namespace SushiAI
