/**************************************************************************/
/* section_seed.hpp                                                       */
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
 * @file section_seed.hpp
 * @brief Declares the reading of a data section's seed.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>

#include "section_keys.hpp"

namespace SushiAI::Vision::Datasets::Detail
{
    /** @brief Reads "seed", 0 when absent; a negative one reinterprets as its 64 bits. */
    [[nodiscard]] inline Result<std::uint64_t> read_section_seed(const Config::Value& section,
                                                                 std::string_view context) noexcept
    {
        const Config::Value absent = Config::Value::integer(0);
        SA_TRY_ASSIGN(const std::int64_t stated,
                      section.at_or(K_SEED_KEY, absent).as_int(named(context, K_SEED_KEY)));
        return static_cast<std::uint64_t>(stated);
    }
} // namespace SushiAI::Vision::Datasets::Detail
