/**************************************************************************/
/* test_cosine_restarts_schedule.cpp                                      */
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
 * @file test_cosine_restarts_schedule.cpp
 * @brief Tests the rate a CosineRestartsSchedule gives each update, its line and its check.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <string>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/cosine_restarts_schedule.hpp>
#include <tolerance.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Optim::CosineRestartsSchedule;
    using SushiAI::Optim::validate_cosine_restarts_schedule;

    /**
     * @brief Bounds the error of a rate that is a few products of doubles of order one; 16 unit
     * roundoffs of double, the smallest power of two that covers 1e-15.
     */
    constexpr double K_RATE_TOLERANCE = 16.0 * TestSupport::unit_roundoff<double>();

    /** @brief Holds the cosine of pi over 4, the weight term a quarter into a cosine decay. */
    constexpr double K_HALF_ROOT_TWO = 0.70710678118654752440;

    /**
     * @brief Returns a rate of 1 after 10 updates of warm-up that decays to 0.2 in cycles
     *        whose first is 40 updates long and whose lengths grow by @p multiplier.
     */
    CosineRestartsSchedule make_schedule(std::int64_t multiplier)
    {
        CosineRestartsSchedule schedule;
        schedule.base_rate = 1.0;
        schedule.warmup_iterations = 10;
        schedule.first_cycle_iterations = 40;
        schedule.cycle_multiplier = multiplier;
        schedule.final_rate = 0.2;
        return schedule;
    }
} // namespace

/** @brief Tests that the warm-up rises linearly from zero towards the base rate. */
TEST(Small_CosineRestartsSchedule, TheWarmupIsLinear)
{
    const CosineRestartsSchedule schedule = make_schedule(1);

    EXPECT_NEAR(schedule.rate_at(0), 0.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(5), 0.5, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(9), 0.9, K_RATE_TOLERANCE);
}

/** @brief Tests the first cycle at its start, quarter and half, against the cosine. */
TEST(Small_CosineRestartsSchedule, ACycleFollowsHalfACosine)
{
    const CosineRestartsSchedule schedule = make_schedule(1);

    EXPECT_NEAR(schedule.rate_at(10), 1.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(20), 0.2 + 0.8 * 0.5 * (1.0 + K_HALF_ROOT_TWO),
                K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(30), 0.6, K_RATE_TOLERANCE);
}

/** @brief Tests that cycles of one length restart at the base rate every such length. */
TEST(Small_CosineRestartsSchedule, CyclesOfOneLengthRestartAtTheBaseRate)
{
    const CosineRestartsSchedule schedule = make_schedule(1);

    EXPECT_NEAR(schedule.rate_at(50), 1.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(70), 0.6, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(90), 1.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(4000030), 0.6, K_RATE_TOLERANCE);
}

/** @brief Tests that with a multiplier of 2 each cycle is twice as long as the one before. */
TEST(Small_CosineRestartsSchedule, AMultiplierOfTwoDoublesEachCycle)
{
    const CosineRestartsSchedule schedule = make_schedule(2);

    // After the warm-up the cycles start at updates 10, 50 and 130 and last 40, 80 and 160.
    EXPECT_NEAR(schedule.rate_at(50), 1.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(70), 0.2 + 0.8 * 0.5 * (1.0 + K_HALF_ROOT_TWO),
                K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(90), 0.6, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(130), 1.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(210), 0.6, K_RATE_TOLERANCE);
}

/** @brief Tests that the last update of a cycle is just above the final rate. */
TEST(Small_CosineRestartsSchedule, ACycleEndsJustAboveTheFinalRate)
{
    const CosineRestartsSchedule schedule = make_schedule(1);

    EXPECT_GT(schedule.rate_at(49), 0.2);
    EXPECT_LT(schedule.rate_at(49), 0.21);
}

/** @brief Tests that a schedule without a warm-up starts its first cycle at update 0. */
TEST(Small_CosineRestartsSchedule, WithoutAWarmupTheFirstRateIsTheBaseRate)
{
    CosineRestartsSchedule schedule = make_schedule(1);
    schedule.warmup_iterations = 0;

    EXPECT_NEAR(schedule.rate_at(0), 1.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(20), 0.6, K_RATE_TOLERANCE);
}

/** @brief Tests the line a schedule prints for a run. */
TEST(Small_CosineRestartsSchedule, TheLineNamesTheCycleAndItsMultiplier)
{
    CosineRestartsSchedule schedule = make_schedule(2);
    schedule.base_rate = 0.5;
    schedule.final_rate = 0.25;

    EXPECT_EQ(schedule.describe(), "scheduled from 0.5, 10 warm-up iterations, cosine to 0.25 "
                                   "in cycles of 40 iterations times 2");
}

/** @brief Tests that a negative iteration stops the process. */
TEST(Medium_CosineRestartsScheduleFatal, ANegativeIterationIsFatal)
{
    const CosineRestartsSchedule schedule = make_schedule(1);

    SA_EXPECT_FATAL(static_cast<void>(schedule.rate_at(-1)), "iteration 0 or later");
}

/** @brief Tests each value the check refuses. */
TEST(Small_CosineRestartsSchedule, TheCheckRefusesWhatRateAtCannotUse)
{
    CosineRestartsSchedule negative_warmup = make_schedule(1);
    negative_warmup.warmup_iterations = -1;
    SA_EXPECT_FAILURE(validate_cosine_restarts_schedule(negative_warmup),
                      StatusCode::InvalidDescription, "warm-up", "negative");

    CosineRestartsSchedule no_cycle = make_schedule(1);
    no_cycle.first_cycle_iterations = 0;
    SA_EXPECT_FAILURE(validate_cosine_restarts_schedule(no_cycle),
                      StatusCode::InvalidDescription, "first cycle of 0 iterations",
                      "at least one");

    CosineRestartsSchedule shrinking = make_schedule(0);
    SA_EXPECT_FAILURE(validate_cosine_restarts_schedule(shrinking),
                      StatusCode::InvalidDescription, "cycle multiplier of 0", "below 1");

    CosineRestartsSchedule negative_final = make_schedule(1);
    negative_final.final_rate = -0.1;
    SA_EXPECT_FAILURE(validate_cosine_restarts_schedule(negative_final),
                      StatusCode::InvalidDescription, "final rate", "negative");

    CosineRestartsSchedule rising = make_schedule(1);
    rising.final_rate = 2.0;
    SA_EXPECT_FAILURE(validate_cosine_restarts_schedule(rising), StatusCode::InvalidDescription,
                      "above the base rate", "cosine_restarts schedule");
}
