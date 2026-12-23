/**************************************************************************/
/* command_line.cpp                                                       */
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
 * @file command_line.cpp
 * @brief Implements read_command_line.
 * @author Mustafa Garip
 */

#include "command_line.hpp"

#include <algorithm>
#include <cstddef>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Returns the rule that spells @p word, or null. */
            [[nodiscard]] const FlagRule* rule_of(SushiRuntime::span<const FlagRule> rules,
                                                  std::string_view word) noexcept
            {
                for (const FlagRule& rule : rules)
                {
                    if (rule.flag == word ||
                        (!rule.short_form.empty() && rule.short_form == word))
                        return &rule;
                }

                return nullptr;
            }
        } // namespace

        Result<std::vector<CommandWord>> read_command_line(
            SushiRuntime::span<const std::string_view> arguments, const CommandSyntax& syntax)
        {
            std::vector<CommandWord> words;
            for (std::size_t at = 0; at < arguments.size(); ++at)
            {
                const std::string_view argument = arguments[at];
                if (argument.size() < 2 || argument.front() != '-')
                {
                    words.push_back(CommandWord{{}, argument});
                    continue;
                }

                const FlagRule* const rule = rule_of(syntax.flags, argument);
                SA_FAIL_IF(rule == nullptr, StatusCode::InvalidDescription,
                           "'{}' is no flag of {}; {}", argument, syntax.program, syntax.usage);
                if (rule->value.empty())
                {
                    words.push_back(CommandWord{rule->flag, {}});
                    continue;
                }

                SA_FAIL_IF(at + 1 == arguments.size(), StatusCode::InvalidDescription,
                           "'{}' names no {}; {}", argument, rule->value, syntax.usage);
                const bool seen = std::any_of(words.begin(), words.end(),
                                              [rule](const CommandWord& word)
                { return word.flag == rule->flag; });
                SA_FAIL_IF(seen, StatusCode::InvalidDescription, "'{}' is given twice; {}",
                           argument, syntax.usage);
                words.push_back(CommandWord{rule->flag, arguments[++at]});
            }

            return std::move(words);
        }

        Result<std::vector<CommandWord>> read_command_line(int argc, char** argv, int first,
                                                           const CommandSyntax& syntax)
        {
            const std::vector<std::string_view> arguments(argv + first, argv + argc);
            return read_command_line({arguments.data(), arguments.size()}, syntax);
        }
    } // namespace Apps
} // namespace SushiAI
