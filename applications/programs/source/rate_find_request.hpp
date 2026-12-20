/**************************************************************************/
/* rate_find_request.hpp                                                  */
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
 * @file rate_find_request.hpp
 * @brief Declares what the command line of `sushiai lr-find` states and how it is read.
 * @author Mustafa Garip
 */

#pragma once

#include <filesystem>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/rate_sweep.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Holds the usage line a refused command line of `sushiai lr-find` quotes. */
        inline constexpr std::string_view K_RATE_FIND_USAGE_LINE =
            "usage: sushiai lr-find <train.json> [--min-rate <rate>] [--max-rate <rate>] "
            "[--steps <count>] [--smoothing <weight>] [--stop-factor <factor>]";

        /** @brief Holds what the command line of one `sushiai lr-find` states. */
        struct RateFindRequest
        {
            std::filesystem::path train_file; /**< The training file the test reads. */
            Train::RateSweepOptions sweep;    /**< The sweep; the defaults where no flag set it. */
        };

        /**
         * @brief Reads the words behind the program name into a request.
         * @return The request; InvalidDescription quoting the usage line for no training file
         *         or more than one, an unknown flag, a flag without a value or given twice,
         *         and naming the flag for a value that is no number of its kind.
         */
        [[nodiscard]] Result<RateFindRequest> read_rate_find_request(
            SushiRuntime::span<const std::string_view> arguments);
    } // namespace Apps
} // namespace SushiAI
