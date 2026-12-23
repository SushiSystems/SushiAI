/**************************************************************************/
/* test_repeated_sampler.cpp                                              */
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
 * @file test_repeated_sampler.cpp
 * @brief Tests that copies of a sample sit side by side.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/data/repeated_sampler.hpp>

using namespace SushiAI;
using SushiAI::Test::require_value;

/** @brief Tests that 3 copies give one sample three times in a row, numbered 0 to 2. */
TEST(Small_RepeatedSampler, CopiesAreAdjacentAndNumbered)
{
    auto sampler = require_value(Data::RepeatedSampler::make(9, 3, 5));

    ASSERT_EQ(sampler->size(), 9u);
    for (std::size_t group = 0; group < 3; ++group)
    {
        const Data::SampleSlot first = sampler->at(0, 3 * group);
        for (std::uint32_t copy = 0; copy < 3; ++copy)
        {
            const Data::SampleSlot slot = sampler->at(0, 3 * group + copy);
            EXPECT_EQ(slot.sample, first.sample);
            EXPECT_EQ(slot.copy, copy);
        }
    }
}
