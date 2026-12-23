/**************************************************************************/
/* dropout_mask.hpp                                                       */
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
 * @file dropout_mask.hpp
 * @brief Declares the counter-based generator that seeds the draws of a dropout site.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiAI
{
    namespace Graph
    {
        /**
         * @brief Returns output @p index of the SplitMix64 sequence seeded with @p state.
         * @return splitmix64_mix(state + (index + 1) * K_SPLITMIX64_INCREMENT), which for one
         *         state maps distinct indices to distinct values.
         */
        [[nodiscard]] std::uint64_t splitmix64_at(std::uint64_t state,
                                                  std::uint64_t index) noexcept;

        /**
         * @brief Returns the seed of dropout site @p site of a trace seeded with @p seed.
         * @param site The order of the site among the random sites of its trace, from 0.
         */
        [[nodiscard]] std::uint64_t dropout_site_seed(std::uint64_t seed,
                                                      std::uint64_t site) noexcept;

    } // namespace Graph
} // namespace SushiAI
