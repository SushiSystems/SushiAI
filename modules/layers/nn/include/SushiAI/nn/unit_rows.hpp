/**************************************************************************/
/* unit_rows.hpp                                                          */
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
 * @file unit_rows.hpp
 * @brief Declares the division of each row by its length, which cosine similarity reads.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/graph/traced.hpp>

namespace SushiAI
{
    namespace Graph
    {
        class GraphBuilder;
    } // namespace Graph

    namespace NN
    {
        /**
         * @brief Emits each of the @p rows leading rows of @p x divided by its L2 length.
         * @return The rows at length 1; a row shorter than 1e-6 is divided by 1e-6.
         */
        [[nodiscard]] Graph::Traced unit_rows(const Graph::GraphBuilder& builder,
                                              const Graph::Traced& x,
                                              std::int64_t rows) noexcept;
    } // namespace NN
} // namespace SushiAI
