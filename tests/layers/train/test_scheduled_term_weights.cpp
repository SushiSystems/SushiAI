/**************************************************************************/
/* test_scheduled_term_weights.cpp                                        */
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
 * @file test_scheduled_term_weights.cpp
 * @brief Tests the ramp of term weights over epochs.
 * @author Mustafa Garip
 */

#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/scheduled_term_weights.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns the weights of one term ramping 0.8 to 0.2 over 4 epochs from epoch 2. */
    std::unique_ptr<const Train::TermWeights> ramp()
    {
        return SaTest::require_value(
            Train::ScheduledTermWeights::make({Train::WeightRamp{0.8, 0.2}}, 2, 4));
    }
} // namespace

/** @brief Tests that the weight holds before the ramp, moves linearly and then holds. */
TEST(Small_ScheduledTermWeights, RampsLinearlyBetweenItsEpochs)
{
    const std::unique_ptr<const Train::TermWeights> held = ramp();
    const auto& weights = static_cast<const Train::ScheduledTermWeights&>(*held);

    EXPECT_DOUBLE_EQ(weights.weight_at(0, 0), 0.8);
    EXPECT_DOUBLE_EQ(weights.weight_at(0, 2), 0.8);
    EXPECT_DOUBLE_EQ(weights.weight_at(0, 4), 0.5);
    EXPECT_DOUBLE_EQ(weights.weight_at(0, 6), 0.2);
    EXPECT_DOUBLE_EQ(weights.weight_at(0, 100), 0.2);
}

/** @brief Tests that a ramp of no epoch, a negative start and a negative weight are refused. */
TEST(Small_ScheduledTermWeights, RefusesAnImpossibleRamp)
{
    SA_EXPECT_FAILURE(Train::ScheduledTermWeights::make({}, 0, 0).status(),
                      StatusCode::InvalidDescription, "at least one epoch");
    SA_EXPECT_FAILURE(Train::ScheduledTermWeights::make({}, -1, 1).status(),
                      StatusCode::InvalidDescription, "epoch 0 or later");
    SA_EXPECT_FAILURE(
        Train::ScheduledTermWeights::make({Train::WeightRamp{1.0, -0.5}}, 0, 1).status(),
        StatusCode::InvalidDescription, "Term 0");
}
