/**************************************************************************/
/* section_numbers.hpp                                                    */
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
 * @file section_numbers.hpp
 * @brief Declares the readers of a number a configuration section may leave out.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>

namespace SushiAI::Data::Sections
{
    /**
     * @brief Reads a key of a section as a number, else returns the fallback.
     * @return The number, or InvalidDescription naming @p context, @p key and the kind found.
     */
    [[nodiscard]] Result<double> real_or(const Config::Value& section, std::string_view key,
                                         double fallback, std::string_view context) noexcept;

    /**
     * @brief Reads a key of a section as a whole number, else returns the fallback.
     * @return The number, or InvalidDescription naming @p context, @p key and the kind found.
     */
    [[nodiscard]] Result<std::int64_t> whole_or(const Config::Value& section, std::string_view key,
                                                std::int64_t fallback,
                                                std::string_view context) noexcept;
} // namespace SushiAI::Data::Sections
