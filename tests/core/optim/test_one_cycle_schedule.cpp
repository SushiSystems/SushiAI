/**************************************************************************/
/* test_one_cycle_schedule.cpp                                            */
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
 * @file test_one_cycle_schedule.cpp
 * @brief Tests the rate a OneCycleSchedule gives each update, the line it prints and its check.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <limits>
#include <string>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/one_cycle_schedule.hpp>
#include <tolerance.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Optim::OneCycleSchedule;
    using SushiAI::Optim::validate_one_cycle_schedule;

    /**
     * @brief Bounds the error of a rate that is a few products of doubles of order one; 16 unit
     * roundoffs of double, the smallest power of two that covers 1e-15.
     */
    constexpr double K_RATE_TOLERANCE = 16.0 * TestSupport::unit_roundoff<double>();

    /**
     * @brief Returns a cycle of 200 updates that rises from 0.1 to 1 by update 50 and falls
     *        to 0.01 by update 200.
     */
    OneCycleSchedule make_schedule()
    {
        OneCycleSchedule schedule;
        schedule.base_rate = 1.0;
        schedule.total_iterations = 200;
        schedule.pct_start = 0.25;
        schedule.div_factor = 10.0;
        schedule.final_div_factor = 100.0;
        return schedule;
    }
} // namespace

/** @brief Tests that the cycle starts at the base rate over div_factor. */
TEST(Small_OneCycleSchedule, TheCycleStartsAtTheBaseRateOverTheDivFactor)
{
    const OneCycleSchedule schedule = make_schedule();

    EXPECT_NEAR(schedule.rate_at(0), 0.1, K_RATE_TOLERANCE);
}

/** @brief Tests the rise at its third, half and end, against the cosine. */
TEST(Small_OneCycleSchedule, TheRiseFollowsHalfACosine)
{
    OneCycleSchedule schedule = make_schedule();
    schedule.total_iterations = 240;

    // The peak is at update 60; the cosine of pi over 3 is one half, so the weight is 3/4.
    EXPECT_NEAR(schedule.rate_at(20), 1.0 - 0.9 * 0.75, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(30), 0.55, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(60), 1.0, K_RATE_TOLERANCE);
}

/** @brief Tests the fall at its third and half, against the cosine. */
TEST(Small_OneCycleSchedule, TheFallFollowsHalfACosine)
{
    const OneCycleSchedule schedule = make_schedule();

    // The fall runs over the 150 updates from 50; a third of it ends at update 100.
    EXPECT_NEAR(schedule.rate_at(100), 0.01 + 0.99 * 0.75, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(125), 0.505, K_RATE_TOLERANCE);
}

/** @brief Tests that the rate is the base rate over final_div_factor from the end on. */
TEST(Small_OneCycleSchedule, TheRateStaysAtTheFinalOne)
{
    const OneCycleSchedule schedule = make_schedule();

    EXPECT_EQ(schedule.rate_at(200), 0.01);
    EXPECT_EQ(schedule.rate_at(1000000), 0.01);
}

/** @brief Tests the share and the two factors a schedule has when none is set. */
TEST(Small_OneCycleSchedule, TheDefaultsAreThreeTenthsTwentyFiveAndTenThousand)
{
    const OneCycleSchedule schedule;

    EXPECT_EQ(schedule.pct_start, 0.3);
    EXPECT_EQ(schedule.div_factor, 25.0);
    EXPECT_EQ(schedule.final_div_factor, 10000.0);
}

/** @brief Tests the line a schedule prints for a run. */
TEST(Small_OneCycleSchedule, TheLineNamesTheThreeRatesAndThePeak)
{
    OneCycleSchedule schedule = make_schedule();
    schedule.base_rate = 0.5;
    schedule.div_factor = 2.0;
    schedule.final_div_factor = 4.0;

    EXPECT_EQ(schedule.describe(),
              "one cycle from 0.25 to 0.5 at 0.25 of 200 iterations, then to 0.125");
}

/** @brief Tests that a negative iteration stops the process. */
TEST(Medium_OneCycleScheduleFatal, ANegativeIterationIsFatal)
{
    const OneCycleSchedule schedule = make_schedule();

    SA_EXPECT_FATAL(static_cast<void>(schedule.rate_at(-1)), "iteration 0 or later");
}

/** @brief Tests each value the check refuses. */
TEST(Small_OneCycleSchedule, TheCheckRefusesWhatRateAtCannotUse)
{
    OneCycleSchedule no_length = make_schedule();
    no_length.total_iterations = 0;
    SA_EXPECT_FAILURE(validate_one_cycle_schedule(no_length), StatusCode::InvalidDescription,
                      "cycle of 0 iterations", "at least one");

    OneCycleSchedule no_rise = make_schedule();
    no_rise.pct_start = 0.0;
    SA_EXPECT_FAILURE(validate_one_cycle_schedule(no_rise), StatusCode::InvalidDescription,
                      "pct_start of 0", "(0, 1)");

    OneCycleSchedule no_fall = make_schedule();
    no_fall.pct_start = 1.0;
    SA_EXPECT_FAILURE(validate_one_cycle_schedule(no_fall), StatusCode::InvalidDescription,
                      "pct_start of 1", "(0, 1)");

    OneCycleSchedule unknown_share = make_schedule();
    unknown_share.pct_start = std::numeric_limits<double>::quiet_NaN();
    SA_EXPECT_FAILURE(validate_one_cycle_schedule(unknown_share),
                      StatusCode::InvalidDescription, "pct_start", "(0, 1)");

    OneCycleSchedule rising_start = make_schedule();
    rising_start.div_factor = 0.5;
    SA_EXPECT_FAILURE(validate_one_cycle_schedule(rising_start), StatusCode::InvalidDescription,
                      "div_factor of 0.5", "below 1");

    OneCycleSchedule endless_fall = make_schedule();
    endless_fall.final_div_factor = std::numeric_limits<double>::infinity();
    SA_EXPECT_FAILURE(validate_one_cycle_schedule(endless_fall), StatusCode::InvalidDescription,
                      "final_div_factor", "not finite");
}
