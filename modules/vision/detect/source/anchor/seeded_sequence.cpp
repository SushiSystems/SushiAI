/**************************************************************************/
/* seeded_sequence.cpp                                                    */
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
 * @file seeded_sequence.cpp
 * @brief Implements the seeded sequence of numbers the anchor clustering draws from.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/detect/anchor/seeded_sequence.hpp>
#include <SushiAI/hash/splitmix64.hpp>

namespace SushiAI::Vision::Detect::Anchor::Detail
{
    namespace
    {
        /** @brief Holds 2^-53, the spacing of the doubles next_unit returns. */
        constexpr double K_UNIT_SPACING = 1.0 / 9007199254740992.0;
    } // namespace

    SeededSequence::SeededSequence(std::uint64_t seed) noexcept : state_(seed)
    {

    }

    std::uint64_t SeededSequence::next() noexcept
    {
        state_ += Hash::K_SPLITMIX64_INCREMENT;
        return Hash::splitmix64_mix(state_);
    }

    double SeededSequence::next_unit() noexcept
    {
        return static_cast<double>(next() >> 11) * K_UNIT_SPACING;
    }
} // namespace SushiAI::Vision::Detect::Anchor::Detail
