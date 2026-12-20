/**************************************************************************/
/* byte_text.hpp                                                          */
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
 * @file byte_text.hpp
 * @brief Declares the text a report prints for a count of bytes.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#pragma once

#include <cstdint>
#include <string>

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @brief Returns @p bytes as a report prints them.
         * @return "<n> bytes" below 1024; above, the count in KiB, MiB or GiB with two digits
         *         behind the point, followed by the exact count in brackets.
         */
        [[nodiscard]] std::string byte_text(std::uint64_t bytes);
    } // namespace Apps
} // namespace SushiAI
