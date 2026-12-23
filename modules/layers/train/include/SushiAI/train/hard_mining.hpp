/**************************************************************************/
/* hard_mining.hpp                                                        */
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
 * @file hard_mining.hpp
 * @brief Declares the mean over the hardest fraction of a set of row losses.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Emits the weighted mean of the largest @p keep_fraction of the row losses.
         *
         * @param losses A [rows] value of losses, at least 0; ties with the last one are kept.
         * @param weights [rows], or K_NO_VALUE for 1 each; a row of weight 0 is not ranked.
         * @param keep_fraction In (0, 1].
         * @return The [1] mean; 0 when no row has a weight. No gradient selects the rows.
         */
        [[nodiscard]] Graph::Traced emit_hardest_mean(const Graph::GraphBuilder& builder,
                                                      const Graph::Graph& graph,
                                                      Graph::ValueID losses,
                                                      Graph::ValueID weights,
                                                      double keep_fraction) noexcept;

    } // namespace Train
} // namespace SushiAI
