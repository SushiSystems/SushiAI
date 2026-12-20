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

#include <cstddef>
#include <limits>
#include <string>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>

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
                const std::string where = SushiLog::format_text("the value of '{}'", K_BUDGET_FLAG);
                SA_TRY_ASSIGN(const Config::Value value, Config::parse_json(text, where));
                SA_TRY_ASSIGN(const std::int64_t mebibytes, value.as_int(where));
                const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() / K_MEBIBYTE;
                SA_FAIL_IF(mebibytes <= 0 || static_cast<std::uint64_t>(mebibytes) > limit,
                           StatusCode::InvalidDescription,
                           "{} is {}, but a budget is a positive count of mebibytes", where,
                           mebibytes);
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

            for (std::size_t at = 1; at < arguments.size(); ++at)
            {
                const std::string_view argument = arguments[at];
                if (argument != K_BUDGET_FLAG)
                {
                    SA_FAIL_IF(argument.substr(0, 1) == "-", StatusCode::InvalidDescription,
                               "'{}' is no flag of inspect; {}", argument, K_INSPECT_USAGE_LINE);
                    SA_FAIL_IF(!request.file.empty(), StatusCode::InvalidDescription,
                               "'{}' is a second file; {}", argument, K_INSPECT_USAGE_LINE);
                    request.file = argument;
                    continue;
                }

                SA_FAIL_IF(request.verb != InspectVerb::Training, StatusCode::InvalidDescription,
                           "'{}' belongs to 'inspect training', which measures a run; {}",
                           argument, K_INSPECT_USAGE_LINE);
                SA_FAIL_IF(request.budget_bytes.has_value(), StatusCode::InvalidDescription,
                           "'{}' is given twice; {}", argument, K_INSPECT_USAGE_LINE);
                SA_FAIL_IF(at + 1 >= arguments.size(), StatusCode::InvalidDescription,
                           "'{}' names no value; {}", argument, K_INSPECT_USAGE_LINE);
                SA_TRY_ASSIGN(request.budget_bytes, read_budget(arguments[++at]));
            }

            SA_FAIL_IF(request.file.empty(), StatusCode::InvalidDescription,
                       "no file was given; {}", K_INSPECT_USAGE_LINE);
            return request;
        }
    } // namespace Apps
} // namespace SushiAI
