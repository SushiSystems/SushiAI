/**************************************************************************/
/* rate_find_request.cpp                                                  */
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
 * @file rate_find_request.cpp
 * @brief Reads the command line of `sushiai lr-find` into the sweep it asks for.
 * @author Mustafa Garip
 */

#include "rate_find_request.hpp"

#include <cstddef>
#include <cstdint>
#include <string>


#include <SushiAI/failure/status.hpp>

#include "command_line.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Pairs a flag with the option of the sweep its value sets. */
            struct SweepFlag
            {
                std::string_view flag;                         /**< The flag as typed. */
                double Train::RateSweepOptions::* real;        /**< The real it sets, or null. */
                std::int64_t Train::RateSweepOptions::* count; /**< The count it sets, or null. */
            };

            /** @brief Holds the flags of the sweep. */
            constexpr SweepFlag K_SWEEP_FLAGS[] = {
                {"--min-rate", &Train::RateSweepOptions::min_rate, nullptr},
                {"--max-rate", &Train::RateSweepOptions::max_rate, nullptr},
                {"--steps", nullptr, &Train::RateSweepOptions::steps},
                {"--smoothing", &Train::RateSweepOptions::smoothing, nullptr},
                {"--stop-factor", &Train::RateSweepOptions::stop_factor, nullptr},
            };

            /** @brief Returns the row of @p argument, or null when it is no flag of the sweep. */
            [[nodiscard]] const SweepFlag* find_sweep_flag(std::string_view argument) noexcept
            {
                for (const SweepFlag& row : K_SWEEP_FLAGS)
                {
                    if (row.flag == argument)
                        return &row;
                }

                return nullptr;
            }

            /**
             * @brief Writes the number @p text spells into the option @p row names.
             * @return What read_flag_number() returns for the option's kind.
             */
            [[nodiscard]] Status set_sweep_option(const SweepFlag& row, std::string_view text,
                                                  Train::RateSweepOptions& sweep)
            {
                if (row.real != nullptr)
                    return read_flag_number(row.flag, text, sweep.*row.real);

                return read_flag_number(row.flag, text, sweep.*row.count);
            }
        } // namespace

        Result<RateFindRequest> read_rate_find_request(
            SushiRuntime::span<const std::string_view> arguments)
        {
            std::vector<FlagRule> flags;
            for (const SweepFlag& row : K_SWEEP_FLAGS)
                flags.push_back(FlagRule{row.flag, {}, "value"});

            const CommandSyntax syntax{"lr-find", K_RATE_FIND_USAGE_LINE,
                                       {flags.data(), flags.size()}};
            SA_TRY_ASSIGN(const std::vector<CommandWord> words,
                          read_command_line(arguments, syntax));
            RateFindRequest request;
            for (const CommandWord& word : words)
            {
                const SweepFlag* const row = find_sweep_flag(word.flag);
                if (row == nullptr)
                {
                    SA_FAIL_IF(!request.train_file.empty(), StatusCode::InvalidDescription,
                               "'{}' is a second training file; {}", word.text,
                               K_RATE_FIND_USAGE_LINE);
                    request.train_file = word.text;
                    continue;
                }

                SA_TRY(set_sweep_option(*row, word.text, request.sweep));
            }

            SA_FAIL_IF(request.train_file.empty(), StatusCode::InvalidDescription,
                       "no training file was given; {}", K_RATE_FIND_USAGE_LINE);

            return request;
        }
    } // namespace Apps
} // namespace SushiAI
