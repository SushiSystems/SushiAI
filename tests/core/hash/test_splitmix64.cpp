/**************************************************************************/
/* test_splitmix64.cpp                                                    */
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
 * @file test_splitmix64.cpp
 * @brief Tests splitmix64 against the published outputs of state 0.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiAI/hash/splitmix64.hpp>

using namespace SushiAI;

/** @brief Tests that the first three draws of state 0 are the published ones. */
TEST(Small_Splitmix64, StateZeroGivesThePublishedDraws)
{
    constexpr std::uint64_t K_STEP = Hash::K_SPLITMIX64_INCREMENT;

    static_assert(Hash::splitmix64_mix(K_STEP) == 0xE220A8397B1DCDAFull, "draw 1");
    EXPECT_EQ(Hash::splitmix64_mix(2 * K_STEP), 0x6E789E6AA1B965F4ull);
    EXPECT_EQ(Hash::splitmix64_mix(3 * K_STEP), 0x06C45D188009454Full);
}
