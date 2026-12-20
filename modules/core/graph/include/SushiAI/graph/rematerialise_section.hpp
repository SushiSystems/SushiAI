/**************************************************************************/
/* rematerialise_section.hpp                                              */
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
 * @file rematerialise_section.hpp
 * @brief Declares the reader of the "rematerialise" value of a training file.
 * @author Mustafa Garip
 */

#pragma once

#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Names the key of a training file that states what a step recomputes. */
        inline constexpr std::string_view K_REMATERIALISE_SECTION = "rematerialise";

        /** @brief Names the value that recomputes a stored im2col result at its later readers. */
        inline constexpr std::string_view K_REMATERIALISE_IM2COL = "im2col";

        /** @brief Names the value that recomputes nothing. */
        inline constexpr std::string_view K_REMATERIALISE_OFF = "off";

        /**
         * @brief Reads the "rematerialise" value of a training file.
         * @param section Null or a string, "im2col" or "off".
         * @return Whether stored im2col results are recomputed, true for null;
         *         InvalidDescription for another kind or another string.
         */
        [[nodiscard]] Result<bool> read_rematerialise_section(
            const Config::Value& section) noexcept;

    } // namespace Graph
} // namespace SushiAI
