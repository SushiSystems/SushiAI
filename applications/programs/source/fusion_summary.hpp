/**************************************************************************/
/* fusion_summary.hpp                                                     */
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
 * @file fusion_summary.hpp
 * @brief Declares the counts a report prints for what the fusion pass did and refused.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#pragma once

#include <cstddef>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/graph/fusion.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Counts the chains that became a node of one fused form. */
        struct FusedCount
        {
            std::string_view form; /**< The form, as Graph::fused_form_name spells it. */
            std::size_t count = 0; /**< The chains that took the form. */
        };

        /** @brief Counts the chains one reason kept from one form or operation. */
        struct DeclineCount
        {
            std::string_view subject;     /**< The form that would have applied, else the op. */
            Graph::FusionDecline reason{}; /**< Why the chains stayed as they were. */
            std::size_t count = 0;        /**< The chains refused for the reason. */
        };

        /** @brief Counts @p fused by form, in the order each form first appears. */
        [[nodiscard]] std::vector<FusedCount> count_fused(
            SushiRuntime::span<const Graph::FusedSubtree> fused);

        /**
         * @brief Counts @p declined by subject and reason, in the order each pair first
         *        appears.
         */
        [[nodiscard]] std::vector<DeclineCount> count_declines(
            SushiRuntime::span<const Graph::DeclinedFusion> declined);
    } // namespace Apps
} // namespace SushiAI
