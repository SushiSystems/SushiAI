/**************************************************************************/
/* splitmix64.hpp                                                         */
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
 * @file splitmix64.hpp
 * @brief Declares the splitmix64 increment and finaliser every seeded draw mixes through.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiAI
{
    namespace Hash
    {
        /** @brief Holds splitmix64's state increment, the golden ratio in 64 bits. */
        constexpr std::uint64_t K_SPLITMIX64_INCREMENT = 0x9E3779B97F4A7C15ull;

        /** @brief Holds the first multiplier of splitmix64's finaliser. */
        constexpr std::uint64_t K_SPLITMIX64_FIRST_MULTIPLIER = 0xBF58476D1CE4E5B9ull;

        /** @brief Holds the second multiplier of splitmix64's finaliser. */
        constexpr std::uint64_t K_SPLITMIX64_SECOND_MULTIPLIER = 0x94D049BB133111EBull;

        /**
         * @brief Returns splitmix64's finalisation of @p value.
         *
         * The draw of state s is splitmix64_mix(s + K_SPLITMIX64_INCREMENT).
         */
        [[nodiscard]] constexpr std::uint64_t splitmix64_mix(std::uint64_t value) noexcept
        {
            value = (value ^ (value >> 30)) * K_SPLITMIX64_FIRST_MULTIPLIER;
            value = (value ^ (value >> 27)) * K_SPLITMIX64_SECOND_MULTIPLIER;
            return value ^ (value >> 31);
        }
    } // namespace Hash
} // namespace SushiAI
