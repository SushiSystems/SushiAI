/**************************************************************************/
/* role_group_assigner.cpp                                                */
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
 * @file role_group_assigner.cpp
 * @brief Implements the assigner that splits the parameters that decay from those that do not.
 * @author Mustafa Garip
 */

#include <SushiAI/train/role_group_assigner.hpp>

#include <iterator>
#include <utility>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/parameter_groups.hpp>

#include "group_section.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Lists the keys a 'parameter_groups' object of this type may carry. */
            constexpr std::string_view K_KEYS[] = {Detail::K_GROUPS_TYPE_KEY};
        } // namespace

        Result<GroupAssignment> RoleGroupAssigner::assign(
            SushiRuntime::span<const ParameterBinding> bindings) const noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [bindings]()
            {
                GroupAssignment assignment;
                assignment.groups.resize(2);
                assignment.groups[K_UNDECAYED_ROLE_GROUP].decays = false;

                assignment.group_of.reserve(bindings.size());
                for (const ParameterBinding& binding : bindings)
                {
                    assignment.group_of.push_back(takes_weight_decay(binding.role)
                                                      ? K_DECAYED_ROLE_GROUP
                                                      : K_UNDECAYED_ROLE_GROUP);
                }

                return assignment;
            });
        }

        Result<std::unique_ptr<ParameterGroupAssigner>> make_role_assigner(
            const Config::Value& section, std::string_view context) noexcept
        {
            const Config::SectionReader reader(section, context);
            SA_TRY(reader.check_object());
            SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, []()
            {
                std::unique_ptr<ParameterGroupAssigner> made =
                    std::make_unique<RoleGroupAssigner>();
                return made;
            });
        }

    } // namespace Train
} // namespace SushiAI
