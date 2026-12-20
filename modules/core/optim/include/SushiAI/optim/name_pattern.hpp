/**************************************************************************/
/* name_pattern.hpp                                                       */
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
 * @file name_pattern.hpp
 * @brief Declares the match of a parameter name against a pattern with '*' wildcards.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @brief Reports whether the whole of @p name matches @p pattern.
         * @param pattern Each '*' stands for any run of characters, an empty one and one with
         *                dots included; every other character stands for itself.
         */
        [[nodiscard]] bool matches_name_pattern(std::string_view pattern,
                                                std::string_view name) noexcept;

        /** @brief Reports whether @p name matches one of @p patterns. */
        [[nodiscard]] bool matches_any_pattern(SushiRuntime::span<const std::string> patterns,
                                               std::string_view name) noexcept;

        /**
         * @brief Checks that @p pattern can match a name.
         * @param where What to call the pattern in a diagnostic.
         * @return InvalidDescription for an empty pattern.
         */
        [[nodiscard]] Status check_name_pattern(std::string_view pattern,
                                                std::string_view where) noexcept;

    } // namespace Optim
} // namespace SushiAI
