/**************************************************************************/
/* convolution_fusion.hpp                                                 */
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
 * @file convolution_fusion.hpp
 * @brief Declares the pass that turns products over gathered windows into convolutions.
 * @author Mustafa Garip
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
         * @brief Rewrites each FLOAT32 product over the windows of an image, with the bias and the
         *        activation behind it, and each gradient of one, into a convolution that reads the
         *        image, and drops the matrices of windows nothing reads.
         * @param observed The values something outside the graph reads; they stay written.
         * @return The number of convolutions written.
         * @pre The insertion order of @p graph is a topological order.
         */
        std::size_t fuse_convolutions(Graph& graph,
                                      SushiRuntime::span<const ValueID> observed) noexcept;

    } // namespace Graph
} // namespace SushiAI
