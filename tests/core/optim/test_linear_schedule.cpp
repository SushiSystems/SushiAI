/**************************************************************************/
/* test_linear_schedule.cpp                                               */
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
 * @file test_linear_schedule.cpp
 * @brief Tests the rate a LinearSchedule gives each update, the line it prints and its check.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <string>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/linear_schedule.hpp>
#include <tolerance.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Optim::LinearSchedule;
    using SushiAI::Optim::validate_linear_schedule;

    /**
     * @brief Bounds the error of a rate that is a few products of doubles of order one; 16 unit
     * roundoffs of double, the smallest power of two that covers 1e-15.
     */
    constexpr double K_RATE_TOLERANCE = 16.0 * TestSupport::unit_roundoff<double>();

    /** @brief Returns a rate of 1 after 10 updates of warm-up that falls to 0.1 by 110. */
    LinearSchedule make_schedule()
    {
        LinearSchedule schedule;
        schedule.base_rate = 1.0;
        schedule.warmup_iterations = 10;
        schedule.total_iterations = 110;
        schedule.final_rate = 0.1;
        return schedule;
    }
} // namespace

/** @brief Tests that the warm-up rises linearly from zero to the base rate. */
TEST(Small_LinearSchedule, TheWarmupIsLinear)
{
    const LinearSchedule schedule = make_schedule();

    EXPECT_NEAR(schedule.rate_at(0), 0.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(1), 0.1, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(5), 0.5, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(10), 1.0, K_RATE_TOLERANCE);
}

/** @brief Tests the decay at its quarter, half and three quarters. */
TEST(Small_LinearSchedule, TheDecayFallsInEqualSteps)
{
    const LinearSchedule schedule = make_schedule();

    EXPECT_NEAR(schedule.rate_at(35), 0.1 + 0.9 * 0.75, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(60), 0.55, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(85), 0.1 + 0.9 * 0.25, K_RATE_TOLERANCE);
}

/** @brief Tests that the rate is the final one from the last iteration of the decay on. */
TEST(Small_LinearSchedule, TheRateStaysAtTheFinalOne)
{
    const LinearSchedule schedule = make_schedule();

    EXPECT_EQ(schedule.rate_at(110), 0.1);
    EXPECT_EQ(schedule.rate_at(1000000), 0.1);
}

/** @brief Tests that a schedule without a warm-up starts at the base rate. */
TEST(Small_LinearSchedule, WithoutAWarmupTheFirstRateIsTheBaseRate)
{
    LinearSchedule schedule = make_schedule();
    schedule.warmup_iterations = 0;

    EXPECT_NEAR(schedule.rate_at(0), 1.0, K_RATE_TOLERANCE);
    EXPECT_LT(schedule.rate_at(1), 1.0);
}

/** @brief Tests that a decay of no length steps from the warm-up to the final rate. */
TEST(Small_LinearSchedule, ADecayOfNoLengthDividesByNothing)
{
    LinearSchedule schedule = make_schedule();
    schedule.total_iterations = schedule.warmup_iterations;

    SA_EXPECT_OK(validate_linear_schedule(schedule));
    EXPECT_NEAR(schedule.rate_at(9), 0.9, K_RATE_TOLERANCE);
    EXPECT_EQ(schedule.rate_at(10), 0.1);
}

/** @brief Tests the line a schedule prints for a run. */
TEST(Small_LinearSchedule, TheLineNamesTheWarmupAndTheEnd)
{
    LinearSchedule schedule = make_schedule();
    schedule.base_rate = 0.5;
    schedule.final_rate = 0.25;

    EXPECT_EQ(schedule.describe(),
              "scheduled from 0.5, 10 warm-up iterations, linear to 0.25 at iteration 110");
}

/** @brief Tests that a negative iteration stops the process. */
TEST(Medium_LinearScheduleFatal, ANegativeIterationIsFatal)
{
    const LinearSchedule schedule = make_schedule();

    SA_EXPECT_FATAL(static_cast<void>(schedule.rate_at(-1)), "iteration 0 or later");
}

/** @brief Tests each value the check refuses. */
TEST(Small_LinearSchedule, TheCheckRefusesWhatRateAtCannotUse)
{
    LinearSchedule negative_warmup = make_schedule();
    negative_warmup.warmup_iterations = -1;
    SA_EXPECT_FAILURE(validate_linear_schedule(negative_warmup),
                      StatusCode::InvalidDescription, "warm-up", "negative");

    LinearSchedule short_decay = make_schedule();
    short_decay.total_iterations = 5;
    SA_EXPECT_FAILURE(validate_linear_schedule(short_decay), StatusCode::InvalidDescription,
                      "ends at iteration 5", "warm-up of 10");

    LinearSchedule negative_final = make_schedule();
    negative_final.final_rate = -0.1;
    SA_EXPECT_FAILURE(validate_linear_schedule(negative_final),
                      StatusCode::InvalidDescription, "final rate", "negative");

    LinearSchedule rising = make_schedule();
    rising.final_rate = 2.0;
    SA_EXPECT_FAILURE(validate_linear_schedule(rising), StatusCode::InvalidDescription,
                      "above the base rate", "linear schedule");
}
