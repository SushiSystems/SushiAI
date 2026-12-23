/**************************************************************************/
/* inspect_request.cpp                                                    */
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
 * @file inspect_request.cpp
 * @brief Reads the verb, the file and the budget of a `sushiai inspect` command line.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include "inspect_request.hpp"

#include <vector>

#include <cstddef>
#include <limits>
#include <string>


#include <SushiAI/failure/status.hpp>

#include "command_line.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Names the flag that states the bytes a run may hold. */
            constexpr std::string_view K_BUDGET_FLAG = "--budget-mib";

            /** @brief Holds the bytes of one mebibyte. */
            constexpr std::uint64_t K_MEBIBYTE = std::uint64_t{1} << 20;

            /** @brief Pairs a verb as typed with what it selects. */
            struct VerbRow
            {
                std::string_view word; /**< The verb as typed. */
                InspectVerb verb;      /**< What the file behind it is. */
            };

            /** @brief Lists the verbs of the program. */
            constexpr VerbRow K_VERBS[] = {{"model", InspectVerb::Model},
                                           {"training", InspectVerb::Training}};

            /** @brief Returns the row of @p word, or null when it is no verb. */
            [[nodiscard]] const VerbRow* find_verb(std::string_view word) noexcept
            {
                for (const VerbRow& row : K_VERBS)
                {
                    if (row.word == word)
                        return &row;
                }
                return nullptr;
            }

            /**
             * @brief Reads @p text as a positive count of mebibytes.
             * @return The bytes, or InvalidDescription naming the flag.
             */
            [[nodiscard]] Result<std::uint64_t> read_budget(std::string_view text)
            {
                std::int64_t mebibytes = 0;
                SA_TRY(read_flag_number(K_BUDGET_FLAG, text, mebibytes));
                const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() / K_MEBIBYTE;
                SA_FAIL_IF(mebibytes <= 0 || static_cast<std::uint64_t>(mebibytes) > limit,
                           StatusCode::InvalidDescription,
                           "the value of '{}' is {}, but a budget is a positive count of "
                           "mebibytes",
                           K_BUDGET_FLAG, mebibytes);
                return static_cast<std::uint64_t>(mebibytes) * K_MEBIBYTE;
            }
        } // namespace

        Result<InspectRequest> read_inspect_request(
            SushiRuntime::span<const std::string_view> arguments)
        {
            SA_FAIL_IF(arguments.empty(), StatusCode::InvalidDescription,
                       "no verb was given; {}", K_INSPECT_USAGE_LINE);
            const VerbRow* const verb = find_verb(arguments[0]);
            SA_FAIL_IF(verb == nullptr, StatusCode::InvalidDescription,
                       "'{}' is no verb of inspect; {}", arguments[0], K_INSPECT_USAGE_LINE);

            InspectRequest request;
            request.verb = verb->verb;

            const FlagRule flags[] = {{K_BUDGET_FLAG, {}, "value"}};
            const CommandSyntax syntax{"inspect", K_INSPECT_USAGE_LINE, flags};
            SA_TRY_ASSIGN(const std::vector<CommandWord> words,
                          read_command_line(arguments.subspan(1), syntax));
            for (const CommandWord& word : words)
            {
                if (word.flag.empty())
                {
                    SA_FAIL_IF(!request.file.empty(), StatusCode::InvalidDescription,
                               "'{}' is a second file; {}", word.text, K_INSPECT_USAGE_LINE);
                    request.file = word.text;
                    continue;
                }

                SA_FAIL_IF(request.verb != InspectVerb::Training, StatusCode::InvalidDescription,
                           "'{}' belongs to 'inspect training', which measures a run; {}",
                           word.flag, K_INSPECT_USAGE_LINE);
                SA_TRY_ASSIGN(request.budget_bytes, read_budget(word.text));
            }

            SA_FAIL_IF(request.file.empty(), StatusCode::InvalidDescription,
                       "no file was given; {}", K_INSPECT_USAGE_LINE);
            return request;
        }
    } // namespace Apps
} // namespace SushiAI
