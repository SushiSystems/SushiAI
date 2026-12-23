/**************************************************************************/
/* parameter_group_assigner.cpp                                           */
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
 * @file parameter_group_assigner.cpp
 * @brief Implements the check of a group assignment and its write into the slots.
 * @author Mustafa Garip
 */

#include <SushiAI/train/parameter_group_assigner.hpp>

#include <utility>
#include <vector>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        Status check_group_assignment(const GroupAssignment& assignment,
                                      std::size_t parameter_count) noexcept
        {
            SA_FAIL_IF(assignment.groups.empty(), StatusCode::InvalidDescription,
                       "A group assignment holds no group");
            SA_FAIL_IF(assignment.group_of.size() != parameter_count,
                       StatusCode::InvalidDescription,
                       "A group assignment names the group of {} parameter(s), but the model "
                       "has {}",
                       assignment.group_of.size(), parameter_count);

            for (std::size_t index = 0; index < assignment.group_of.size(); ++index)
            {
                SA_FAIL_IF(assignment.group_of[index] >= assignment.groups.size(),
                           StatusCode::InvalidDescription,
                           "A group assignment puts parameter {} in group {}, but it holds {} "
                           "group(s)",
                           index, assignment.group_of[index], assignment.groups.size());
            }

            return Status();
        }

        Result<std::vector<Optim::ParameterGroup>> assign_slot_groups(
            const ParameterGroupAssigner& assigner,
            SushiRuntime::span<const ParameterBinding> bindings,
            SushiRuntime::span<Optim::ParameterSlot> slots) noexcept
        {
            // A frozen parameter has a binding and no slot, so the assigner sees the others.
            std::vector<ParameterBinding> trained;
            SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate,
                                          [&trained, bindings]() -> Status
            {
                for (const ParameterBinding& binding : bindings)
                {
                    if (binding.trainable)
                        trained.push_back(binding);
                }

                return Status();
            }));
            bindings = SushiRuntime::span<const ParameterBinding>(trained.data(), trained.size());

            SA_FAIL_IF(slots.size() != bindings.size(), StatusCode::InvalidDescription,
                       "{} slot(s) cannot take the groups of {} trainable parameter(s)",
                       slots.size(), bindings.size());

            SA_TRY_ASSIGN(GroupAssignment assignment, assigner.assign(bindings));
            SA_TRY(check_group_assignment(assignment, bindings.size()));

            for (std::size_t index = 0; index < slots.size(); ++index)
                slots[index].group_id = assignment.group_of[index];

            return std::move(assignment.groups);
        }

    } // namespace Train
} // namespace SushiAI
