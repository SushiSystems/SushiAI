/**************************************************************************/
/* test_inverse_sqrt_schedule.cpp                                         */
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
 * @file test_inverse_sqrt_schedule.cpp
 * @brief Tests the rate an InverseSqrtSchedule gives each update, its line and its check.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <string>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/inverse_sqrt_schedule.hpp>
#include <tolerance.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Optim::InverseSqrtSchedule;
    using SushiAI::Optim::validate_inverse_sqrt_schedule;

    /**
     * @brief Bounds the error of a rate that is a few products of doubles of order one; 16 unit
     * roundoffs of double, the smallest power of two that covers 1e-15.
     */
    constexpr double K_RATE_TOLERANCE = 16.0 * TestSupport::unit_roundoff<double>();

    /** @brief Returns a rate of 1 after 100 updates of warm-up that falls no lower than 0.1. */
    InverseSqrtSchedule make_schedule()
    {
        InverseSqrtSchedule schedule;
        schedule.base_rate = 1.0;
        schedule.warmup_iterations = 100;
        schedule.final_rate = 0.1;
        return schedule;
    }
} // namespace

/** @brief Tests that the warm-up rises linearly from zero to the base rate. */
TEST(Small_InverseSqrtSchedule, TheWarmupIsLinear)
{
    const InverseSqrtSchedule schedule = make_schedule();

    EXPECT_NEAR(schedule.rate_at(0), 0.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(50), 0.5, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(100), 1.0, K_RATE_TOLERANCE);
}

/** @brief Tests that four times the updates halve the rate. */
TEST(Small_InverseSqrtSchedule, TheRateFallsByTheRootOfTheUpdateCount)
{
    const InverseSqrtSchedule schedule = make_schedule();

    EXPECT_NEAR(schedule.rate_at(400), 0.5, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(1600), 0.25, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(6400), 0.125, K_RATE_TOLERANCE);
}

/** @brief Tests that the rate stops at the final one, which the fall alone would pass. */
TEST(Small_InverseSqrtSchedule, TheRateStopsAtTheFinalOne)
{
    const InverseSqrtSchedule schedule = make_schedule();

    // The fall alone gives 0.05 at update 40000 and 0.001 at update 100000000.
    EXPECT_EQ(schedule.rate_at(40000), 0.1);
    EXPECT_EQ(schedule.rate_at(100000000), 0.1);
}

/** @brief Tests that a final rate of zero leaves the fall as it is. */
TEST(Small_InverseSqrtSchedule, AFinalRateOfZeroNeverStopsTheFall)
{
    InverseSqrtSchedule schedule = make_schedule();
    schedule.final_rate = 0.0;

    EXPECT_NEAR(schedule.rate_at(40000), 0.05, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(100000000), 0.001, K_RATE_TOLERANCE);
}

/** @brief Tests the line a schedule prints for a run. */
TEST(Small_InverseSqrtSchedule, TheLineNamesTheWarmupAndTheFloor)
{
    InverseSqrtSchedule schedule = make_schedule();
    schedule.base_rate = 0.5;
    schedule.final_rate = 0.25;

    EXPECT_EQ(schedule.describe(),
              "scheduled from 0.5, 100 warm-up iterations, inverse square root down to 0.25");
}

/** @brief Tests that a negative iteration stops the process. */
TEST(Medium_InverseSqrtScheduleFatal, ANegativeIterationIsFatal)
{
    const InverseSqrtSchedule schedule = make_schedule();

    SA_EXPECT_FATAL(static_cast<void>(schedule.rate_at(-1)), "iteration 0 or later");
}

/** @brief Tests each value the check refuses. */
TEST(Small_InverseSqrtSchedule, TheCheckRefusesWhatRateAtCannotUse)
{
    InverseSqrtSchedule no_warmup = make_schedule();
    no_warmup.warmup_iterations = 0;
    SA_EXPECT_FAILURE(validate_inverse_sqrt_schedule(no_warmup), StatusCode::InvalidDescription,
                      "warm-up of 0 iterations", "at least one");

    InverseSqrtSchedule negative_warmup = make_schedule();
    negative_warmup.warmup_iterations = -1;
    SA_EXPECT_FAILURE(validate_inverse_sqrt_schedule(negative_warmup),
                      StatusCode::InvalidDescription, "warm-up of -1 iterations");

    InverseSqrtSchedule negative_final = make_schedule();
    negative_final.final_rate = -0.1;
    SA_EXPECT_FAILURE(validate_inverse_sqrt_schedule(negative_final),
                      StatusCode::InvalidDescription, "final rate", "negative");

    InverseSqrtSchedule rising = make_schedule();
    rising.final_rate = 2.0;
    SA_EXPECT_FAILURE(validate_inverse_sqrt_schedule(rising), StatusCode::InvalidDescription,
                      "above the base rate", "inverse_sqrt schedule");
}
