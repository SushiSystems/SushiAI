/**************************************************************************/
/* section_numbers.cpp                                                    */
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
 * @file section_numbers.cpp
 * @brief Implements the readers of a number a configuration section may leave out.
 * @author Mustafa Garip
 */

#include "section_numbers.hpp"

#include <string>

#include <SushiAI/config/section_reader.hpp>

namespace SushiAI::Data::Sections
{
    Result<double> real_or(const Config::Value& section, std::string_view key, double fallback,
                           std::string_view context) noexcept
    {
        if (!section.has(key))
            return fallback;

        const std::string where = Config::member_of(context, key);
        SA_TRY_ASSIGN(const Config::Value& stated, section.at(key, where));
        return Config::read_real(stated, where);
    }

    Result<std::int64_t> whole_or(const Config::Value& section, std::string_view key,
                                  std::int64_t fallback, std::string_view context) noexcept
    {
        if (!section.has(key))
            return fallback;

        const std::string where = Config::member_of(context, key);
        SA_TRY_ASSIGN(const Config::Value& stated, section.at(key, where));
        return Config::read_whole(stated, where);
    }
} // namespace SushiAI::Data::Sections
