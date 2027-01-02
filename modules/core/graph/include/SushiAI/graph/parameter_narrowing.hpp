/**************************************************************************/
/* parameter_narrowing.hpp                                                */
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
 * @file parameter_narrowing.hpp
 * @brief Declares narrow_parameters, which moves the casts of the weights out of a graph.
 * @author Mustafa Garip
 * @see the fusion and precision document in the version history
 */

#pragma once

#include <cstddef>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/graph/ir.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /**
         * @brief Gives each state leaf that only casts to one narrower type read that type, and
         *        drops those casts; whoever binds the leaf converts its tensor once.
         * @param observed The values read by id outside the graph; they keep their type.
         * @return How many leaves changed their type.
         */
        std::size_t narrow_parameters(Graph& graph,
                                      SushiRuntime::span<const ValueID> observed) noexcept;
    } // namespace Graph
} // namespace SushiAI
