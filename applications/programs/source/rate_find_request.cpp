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

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>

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
             * @return Success, or InvalidDescription naming the flag for a text that is no
             *         number of the option's kind.
             */
            [[nodiscard]] Status set_sweep_option(const SweepFlag& row, std::string_view text,
                                                  Train::RateSweepOptions& sweep)
            {
                const std::string where = SushiLog::format_text("the value of '{}'", row.flag);
                SA_TRY_ASSIGN(const Config::Value value, Config::parse_json(text, where));

                if (row.real != nullptr)
                {
                    SA_TRY_ASSIGN(sweep.*row.real, value.as_real(where));
                    return Status();
                }

                SA_TRY_ASSIGN(sweep.*row.count, value.as_int(where));
                return Status();
            }
        } // namespace

        Result<RateFindRequest> read_rate_find_request(
            SushiRuntime::span<const std::string_view> arguments)
        {
            RateFindRequest request;
            bool is_set[sizeof(K_SWEEP_FLAGS) / sizeof(K_SWEEP_FLAGS[0])] = {};

            for (std::size_t at = 0; at < arguments.size(); ++at)
            {
                const std::string_view argument = arguments[at];
                const SweepFlag* const row = find_sweep_flag(argument);

                if (row == nullptr)
                {
                    SA_FAIL_IF(argument.substr(0, 1) == "-", StatusCode::InvalidDescription,
                               "'{}' is no flag of lr-find; {}", argument,
                               K_RATE_FIND_USAGE_LINE);
                    SA_FAIL_IF(!request.train_file.empty(), StatusCode::InvalidDescription,
                               "'{}' is a second training file; {}", argument,
                               K_RATE_FIND_USAGE_LINE);
                    request.train_file = argument;
                    continue;
                }

                bool& seen = is_set[row - K_SWEEP_FLAGS];
                SA_FAIL_IF(seen, StatusCode::InvalidDescription, "'{}' is given twice; {}",
                           argument, K_RATE_FIND_USAGE_LINE);
                SA_FAIL_IF(at + 1 >= arguments.size(), StatusCode::InvalidDescription,
                           "'{}' names no value; {}", argument, K_RATE_FIND_USAGE_LINE);
                SA_TRY(set_sweep_option(*row, arguments[++at], request.sweep));
                seen = true;
            }

            SA_FAIL_IF(request.train_file.empty(), StatusCode::InvalidDescription,
                       "no training file was given; {}", K_RATE_FIND_USAGE_LINE);

            return request;
        }
    } // namespace Apps
} // namespace SushiAI
