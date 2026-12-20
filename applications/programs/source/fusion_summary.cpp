/**************************************************************************/
/* fusion_summary.cpp                                                     */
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
 * @file fusion_summary.cpp
 * @brief Groups the chains of a fusion report by form and by the reason of a refusal.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include "fusion_summary.hpp"

#include <SushiAI/ops/ops.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Returns the form a refused chain would have taken, else its operation. */
            [[nodiscard]] std::string_view subject_of(const Graph::DeclinedFusion& refused) noexcept
            {
                if (refused.form != Graph::FusedForm::None)
                    return Graph::fused_form_name(refused.form);
                return Ops::name_of(refused.op);
            }
        } // namespace

        std::vector<FusedCount> count_fused(SushiRuntime::span<const Graph::FusedSubtree> fused)
        {
            std::vector<FusedCount> counts;

            for (const Graph::FusedSubtree& subtree : fused)
            {
                const std::string_view form = Graph::fused_form_name(subtree.form);
                std::size_t index = 0;
                while (index < counts.size() && counts[index].form != form)
                    ++index;
                if (index == counts.size())
                    counts.push_back(FusedCount{form, 0});
                ++counts[index].count;
            }

            return counts;
        }

        std::vector<DeclineCount> count_declines(
            SushiRuntime::span<const Graph::DeclinedFusion> declined)
        {
            std::vector<DeclineCount> counts;

            for (const Graph::DeclinedFusion& refused : declined)
            {
                const std::string_view subject = subject_of(refused);
                std::size_t index = 0;
                while (index < counts.size()
                       && (counts[index].subject != subject
                           || counts[index].reason != refused.reason))
                    ++index;
                if (index == counts.size())
                    counts.push_back(DeclineCount{subject, refused.reason, 0});
                ++counts[index].count;
            }

            return counts;
        }
    } // namespace Apps
} // namespace SushiAI
