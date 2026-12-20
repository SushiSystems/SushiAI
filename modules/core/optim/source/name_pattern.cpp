/**************************************************************************/
/* name_pattern.cpp                                                       */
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
 * @file name_pattern.cpp
 * @brief Implements the match of a parameter name against a pattern with '*' wildcards.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/name_pattern.hpp>

#include <cstddef>
#include <SushiAI/failure/check.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Holds the character that stands for any run of characters. */
            constexpr char K_WILDCARD = '*';
        } // namespace

        bool matches_name_pattern(std::string_view pattern, std::string_view name) noexcept
        {
            std::size_t at_pattern = 0;
            std::size_t at_name = 0;
            std::size_t last_wildcard = std::string_view::npos;
            std::size_t resume_name = 0;

            while (at_name < name.size())
            {
                if (at_pattern < pattern.size() && pattern[at_pattern] == K_WILDCARD)
                {
                    last_wildcard = at_pattern++;
                    resume_name = at_name;
                }
                else if (at_pattern < pattern.size() && pattern[at_pattern] == name[at_name])
                {
                    ++at_pattern;
                    ++at_name;
                }
                else if (last_wildcard != std::string_view::npos)
                {
                    // The last wildcard takes one more character of the name.
                    at_pattern = last_wildcard + 1;
                    at_name = ++resume_name;
                }
                else
                {
                    return false;
                }
            }

            while (at_pattern < pattern.size() && pattern[at_pattern] == K_WILDCARD)
                ++at_pattern;

            return at_pattern == pattern.size();
        }

        bool matches_any_pattern(SushiRuntime::span<const std::string> patterns,
                                 std::string_view name) noexcept
        {
            for (const std::string& pattern : patterns)
            {
                if (matches_name_pattern(pattern, name))
                    return true;
            }

            return false;
        }

        Status check_name_pattern(std::string_view pattern, std::string_view where) noexcept
        {
            SA_FAIL_IF(pattern.empty(), StatusCode::InvalidDescription,
                       "{} is empty; a pattern is a parameter name in which each '*' stands "
                       "for any run of characters",
                       where);
            return Status();
        }

    } // namespace Optim
} // namespace SushiAI
