/**************************************************************************/
/* group_section.cpp                                                      */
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
 * @file group_section.cpp
 * @brief Implements what the readers of a 'parameter_groups' section share.
 * @author Mustafa Garip
 */

#include "group_section.hpp"

#include <cstddef>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/optim/name_pattern.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace Detail
        {
            Result<std::vector<std::string>> read_patterns(const Config::SectionReader& reader,
                                                           std::string_view key)
            {
                std::vector<std::string> patterns;
                if (!reader.has(key))
                    return patterns;

                const std::string where = reader.member(key);
                SA_TRY_ASSIGN(const Config::Value* const member, reader.find(key));
                SA_TRY_ASSIGN(const std::vector<Config::Value>* const entries,
                              Config::read_array(*member, where));

                patterns.reserve(entries->size());
                for (std::size_t index = 0; index < entries->size(); ++index)
                {
                    const std::string entry = Config::entry_of(where, index);
                    SA_TRY_ASSIGN(const std::string* const pattern,
                                  Config::read_string((*entries)[index], entry));
                    SA_TRY(Optim::check_name_pattern(*pattern, entry));
                    patterns.push_back(*pattern);
                }

                return patterns;
            }

            Status check_patterns_used(SushiRuntime::span<const std::string> patterns,
                                       SushiRuntime::span<const ParameterBinding> bindings,
                                       std::string_view where)
            {
                for (const std::string& pattern : patterns)
                {
                    bool used = false;
                    for (const ParameterBinding& binding : bindings)
                        used = used || Optim::matches_name_pattern(pattern, binding.name);

                    SA_FAIL_IF(!used, StatusCode::InvalidDescription,
                               "{} holds the pattern '{}', which matches the name of no "
                               "parameter of the model",
                               where, pattern);
                }

                return Status();
            }

        } // namespace Detail
    } // namespace Train
} // namespace SushiAI
