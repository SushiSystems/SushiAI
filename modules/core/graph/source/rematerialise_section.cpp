/**************************************************************************/
/* rematerialise_section.cpp                                              */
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
 * @file rematerialise_section.cpp
 * @brief Implements the reader of the "rematerialise" value of a training file.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/rematerialise_section.hpp>

#include <string>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Graph
    {
        Result<bool> read_rematerialise_section(const Config::Value& section) noexcept
        {
            if (section.is_null())
                return true;

            SA_TRY_ASSIGN(const std::string* const stated,
                          Config::read_string(section, K_REMATERIALISE_SECTION));
            SA_FAIL_IF(*stated != K_REMATERIALISE_IM2COL && *stated != K_REMATERIALISE_OFF,
                       StatusCode::InvalidDescription, "{} is '{}'; it names \"{}\" or \"{}\"",
                       K_REMATERIALISE_SECTION, *stated, K_REMATERIALISE_IM2COL,
                       K_REMATERIALISE_OFF);
            return *stated == K_REMATERIALISE_IM2COL;
        }

    } // namespace Graph
} // namespace SushiAI
