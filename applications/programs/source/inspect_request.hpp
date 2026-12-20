/**************************************************************************/
/* inspect_request.hpp                                                    */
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
 * @file inspect_request.hpp
 * @brief Declares what the command line of `sushiai inspect` states.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Holds the usage line a refused command line of `sushiai inspect` quotes. */
        inline constexpr std::string_view K_INSPECT_USAGE_LINE =
            "usage: sushiai inspect model <model.json> | sushiai inspect training <train.json> "
            "[--budget-mib <count>]";

        /** @brief Names what `sushiai inspect` reads. */
        enum class InspectVerb : std::uint8_t
        {
            Model,    /**< A model file: its parameters and buffers. */
            Training, /**< A training file: its model, its graph and the bytes of its run. */
        };

        /** @brief Holds what the command line of one `sushiai inspect` states. */
        struct InspectRequest
        {
            InspectVerb verb = InspectVerb::Model;     /**< What the file is. */
            std::filesystem::path file;                /**< The model or the training file. */
            std::optional<std::uint64_t> budget_bytes; /**< The bytes the run may hold. */
        };

        /**
         * @brief Reads the words behind the program name into a request.
         * @return The request; InvalidDescription quoting the usage line for no verb or an
         *         unknown one, no file or a second one, an unknown flag, a budget for a model,
         *         a flag without a value or given twice, and a budget that is no positive count.
         */
        [[nodiscard]] Result<InspectRequest> read_inspect_request(
            SushiRuntime::span<const std::string_view> arguments);
    } // namespace Apps
} // namespace SushiAI
