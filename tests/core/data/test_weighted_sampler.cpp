/**************************************************************************/
/* test_weighted_sampler.cpp                                              */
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
 * @file test_weighted_sampler.cpp
 * @brief Tests the counts systematic sampling gives.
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
#include <SushiAI/data/weighted_sampler.hpp>

using namespace SushiAI;
using SushiAI::Test::require_value;

/** @brief Tests that weights 3 and 1 over 4 draws give 3 and 1 in every epoch. */
TEST(Small_WeightedSampler, AnEpochDrawsInProportionToTheWeights)
{
    auto sampler = require_value(Data::WeightedSampler::make({3.0, 1.0}, 4, 11));

    for (std::int64_t epoch = 0; epoch < 8; ++epoch)
    {
        std::size_t first = 0;
        for (std::size_t position = 0; position < sampler->size(); ++position)
            first += sampler->at(epoch, position).sample == 0 ? 1 : 0;

        EXPECT_EQ(first, 3u) << "epoch " << epoch;
    }
}
