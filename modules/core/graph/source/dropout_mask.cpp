/**************************************************************************/
/* dropout_mask.cpp                                                       */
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
 * @file dropout_mask.cpp
 * @brief Implements the SplitMix64 sequence that seeds the draws of a dropout site.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/dropout_mask.hpp>
#include <SushiAI/hash/splitmix64.hpp>

#include <cstdint>

namespace SushiAI
{
    namespace Graph
    {
        std::uint64_t splitmix64_at(std::uint64_t state, std::uint64_t index) noexcept
        {
            return Hash::splitmix64_mix(state + (index + 1u) * Hash::K_SPLITMIX64_INCREMENT);
        }

        std::uint64_t dropout_site_seed(std::uint64_t seed, std::uint64_t site) noexcept
        {
            return splitmix64_at(seed, site);
        }

    } // namespace Graph
} // namespace SushiAI
