/**************************************************************************/
/* parameter_group_registry.cpp                                           */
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
 * @file parameter_group_registry.cpp
 * @brief Implements the reader of the 'parameter_groups' value of a training file.
 * @author Mustafa Garip
 */

#include <SushiAI/train/parameter_group_registry.hpp>

#include <cstddef>
#include <string>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/pattern_group_assigner.hpp>

#include "group_section.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Returns the type of every registry row, quoted, comma separated. */
            [[nodiscard]] std::string list_types()
            {
                std::array<std::string_view, K_GROUP_ASSIGNER_REGISTRY.size()> types{};
                for (std::size_t index = 0; index < types.size(); ++index)
                    types[index] = K_GROUP_ASSIGNER_REGISTRY[index].type;
                return Config::list_quoted(Config::KeySpan(types.data(), types.size()));
            }

            /** @brief Builds the assigner the "type" of the object @p section names. */
            [[nodiscard]] Result<std::unique_ptr<ParameterGroupAssigner>> read_typed(
                const Config::Value& section)
            {
                const Config::SectionReader reader(section, K_PARAMETER_GROUPS_SECTION);
                const std::string where = reader.member(Detail::K_GROUPS_TYPE_KEY);
                SA_TRY_ASSIGN(const Config::Value* const member,
                              reader.find(Detail::K_GROUPS_TYPE_KEY));
                SA_TRY_ASSIGN(const std::string* const type, Config::read_string(*member, where));

                const GroupAssignerEntry* found = nullptr;
                for (const GroupAssignerEntry& entry : K_GROUP_ASSIGNER_REGISTRY)
                {
                    if (entry.type == *type)
                        found = &entry;
                }

                SA_FAIL_IF(found == nullptr, StatusCode::InvalidDescription,
                           "{} is '{}', which is no rule for parameter groups; this build "
                           "has: {}",
                           where, *type, list_types());
                return found->make(section, K_PARAMETER_GROUPS_SECTION);
            }

            /** @brief Reads a value that is not null; an allocation throw escapes. */
            [[nodiscard]] Result<std::unique_ptr<ParameterGroupAssigner>> read_stated(
                const Config::Value& section)
            {
                if (section.kind() == Config::Kind::Array)
                    return make_pattern_assigner(section, K_PARAMETER_GROUPS_SECTION);

                SA_FAIL_IF(section.kind() != Config::Kind::Object,
                           StatusCode::InvalidDescription,
                           "{} must be an array or an object, but it is {}",
                           K_PARAMETER_GROUPS_SECTION, Config::kind_name(section.kind()));
                return read_typed(section);
            }
        } // namespace

        Result<std::unique_ptr<ParameterGroupAssigner>> read_parameter_groups(
            const Config::Value& section) noexcept
        {
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate,
                [&section]() -> Result<std::unique_ptr<ParameterGroupAssigner>>
            {
                if (!section.is_null())
                    return read_stated(section);

                std::unique_ptr<ParameterGroupAssigner> made =
                    std::make_unique<RoleGroupAssigner>();
                return made;
            });
        }

    } // namespace Train
} // namespace SushiAI
