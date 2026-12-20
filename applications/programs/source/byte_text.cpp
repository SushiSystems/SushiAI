/**************************************************************************/
/* byte_text.cpp                                                          */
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
 * @file byte_text.cpp
 * @brief Writes a count of bytes in the largest binary unit it fills.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include "byte_text.hpp"

#include <string_view>

#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Names a binary unit and the bytes it holds. */
            struct ByteUnit
            {
                std::string_view name; /**< What the report prints behind the count. */
                std::uint64_t bytes;   /**< The bytes of one unit. */
            };

            /** @brief Lists the units a report uses, largest first. */
            constexpr ByteUnit K_BYTE_UNITS[] = {{"GiB", std::uint64_t{1} << 30},
                                                 {"MiB", std::uint64_t{1} << 20},
                                                 {"KiB", std::uint64_t{1} << 10}};
        } // namespace

        std::string byte_text(std::uint64_t bytes)
        {
            for (const ByteUnit& unit : K_BYTE_UNITS)
            {
                if (bytes >= unit.bytes)
                {
                    const double count =
                        static_cast<double>(bytes) / static_cast<double>(unit.bytes);
                    return SushiLog::format_text("{} {} ({} bytes)", SushiLog::fixed(count, 2),
                                                 unit.name, bytes);
                }
            }

            return SushiLog::format_text("{} bytes", bytes);
        }
    } // namespace Apps
} // namespace SushiAI
