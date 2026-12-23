/**************************************************************************/
/* lora_plus_assigner.cpp                                                 */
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
 * @file lora_plus_assigner.cpp
 * @brief Implements the LoRA+ rate groups.
 * @author Mustafa Garip
 */

#include <SushiAI/train/lora_plus_assigner.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string_view>
#include <utility>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            constexpr std::string_view K_RAISED_SUFFIX = ".lora_b";

            /** @brief Reports whether @p name is the up matrix of a LoRA pair. */
            [[nodiscard]] bool is_up_matrix(std::string_view name) noexcept
            {
                return name.size() >= K_RAISED_SUFFIX.size() &&
                       name.substr(name.size() - K_RAISED_SUFFIX.size()) == K_RAISED_SUFFIX;
            }

            /** @brief Moves each up matrix of @p assignment to a copy of its group. */
            void raise_up_matrices(GroupAssignment& assignment,
                                   SushiRuntime::span<const ParameterBinding> bindings,
                                   double ratio)
            {
                std::map<std::uint32_t, std::uint32_t> raised;
                for (std::size_t i = 0; i < bindings.size(); ++i)
                {
                    if (!is_up_matrix(bindings[i].name))
                        continue;

                    const std::uint32_t source = assignment.group_of[i];
                    const auto next = static_cast<std::uint32_t>(assignment.groups.size());
                    const auto [at, fresh] = raised.emplace(source, next);
                    if (fresh)
                    {
                        Optim::ParameterGroup group = assignment.groups[source];
                        group.lr_scale *= ratio;
                        assignment.groups.push_back(group);
                    }

                    assignment.group_of[i] = at->second;
                }
            }
        } // namespace

        LoraPlusAssigner::LoraPlusAssigner(std::unique_ptr<ParameterGroupAssigner> rules,
                                           double ratio) noexcept
            : rules_(std::move(rules)), ratio_(ratio)
        {

        }

        Result<GroupAssignment> LoraPlusAssigner::assign(
            SushiRuntime::span<const ParameterBinding> bindings) const noexcept
        {
            SA_TRY_ASSIGN(GroupAssignment assignment, rules_->assign(bindings));
            SA_TRY(check_group_assignment(assignment, bindings.size()));

            SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                raise_up_matrices(assignment, bindings, ratio_);
                return Status();
            }));

            return std::move(assignment);
        }

    } // namespace Train
} // namespace SushiAI
