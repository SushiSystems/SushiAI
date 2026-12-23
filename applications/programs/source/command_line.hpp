/**************************************************************************/
/* command_line.hpp                                                       */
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
 * @file command_line.hpp
 * @brief Declares read_command_line, the one reader of the flags of the programs.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Names one flag a program reads. */
        struct FlagRule
        {
            std::string_view flag;       /**< As typed, such as "--output". */
            std::string_view short_form; /**< Another spelling, such as "-o"; empty for none. */
            std::string_view value;      /**< What its value is; empty for a switch. */
        };

        /** @brief Holds one word of a read command line. */
        struct CommandWord
        {
            std::string_view flag; /**< The rule's flag; empty for a positional word. */
            std::string_view text; /**< The flag's value or the positional word. */
        };

        /** @brief Names how a command line is read and refused. */
        struct CommandSyntax
        {
            std::string_view program;                 /**< Named in a refusal, "prune". */
            std::string_view usage;                   /**< Quoted in a refusal. */
            SushiRuntime::span<const FlagRule> flags; /**< Every flag the program reads. */
        };

        /**
         * @brief Splits @p arguments into flags with their values and positional words.
         * @return The words in order, a short form under its flag's name; InvalidDescription
         *         for an unknown flag, a flag without its value or a valued flag given twice.
         */
        [[nodiscard]] Result<std::vector<CommandWord>> read_command_line(
            SushiRuntime::span<const std::string_view> arguments, const CommandSyntax& syntax);

        /**
         * @brief Reads the words of @p argv from the index @p first on, as the span form does.
         * @pre first <= argc.
         */
        [[nodiscard]] Result<std::vector<CommandWord>> read_command_line(
            int argc, char** argv, int first, const CommandSyntax& syntax);

        /**
         * @brief Writes the number @p text, the value of @p flag, spells into @p value.
         * @tparam Number A floating point or an integer type.
         * @return InvalidDescription naming the flag for a text that is no number of the kind.
         */
        template<typename Number>
        [[nodiscard]] Status read_flag_number(std::string_view flag, std::string_view text,
                                              Number& value)
        {
            const std::string where = "the value of '" + std::string(flag) + "'";
            SA_TRY_ASSIGN(const Config::Value parsed, Config::parse_json(text, where));
            if constexpr (std::is_floating_point_v<Number>)
            {
                SA_TRY_ASSIGN(value, parsed.as_real(where));
            }
            else
            {
                SA_TRY_ASSIGN(value, parsed.as_int(where));
            }

            return Status();
        }
    } // namespace Apps
} // namespace SushiAI
