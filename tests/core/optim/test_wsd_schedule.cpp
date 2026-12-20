/**************************************************************************/
/* test_wsd_schedule.cpp                                                  */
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
 * @file test_wsd_schedule.cpp
 * @brief Tests the rate a WSDSchedule gives each update, the line it prints and its check.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <string>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/wsd_schedule.hpp>
#include <tolerance.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Optim::decay_shape_name;
    using SushiAI::Optim::DecayShape;
    using SushiAI::Optim::validate_wsd_schedule;
    using SushiAI::Optim::WSDSchedule;

    /**
     * @brief Bounds the error of a rate that is a few products of doubles of order one; 16 unit
     * roundoffs of double, the smallest power of two that covers 1e-15.
     */
    constexpr double K_RATE_TOLERANCE = 16.0 * TestSupport::unit_roundoff<double>();

    /** @brief Holds the cosine of pi over 4, the weight term a quarter into a cosine decay. */
    constexpr double K_HALF_ROOT_TWO = 0.70710678118654752440;

    /**
     * @brief Returns a rate of 1 after 10 updates of warm-up, held for 20, that decays to 0.2
     *        over the 40 updates from iteration 30.
     */
    WSDSchedule make_schedule(DecayShape shape)
    {
        WSDSchedule schedule;
        schedule.base_rate = 1.0;
        schedule.warmup_iterations = 10;
        schedule.stable_iterations = 20;
        schedule.decay_iterations = 40;
        schedule.decay_shape = shape;
        schedule.final_rate = 0.2;
        return schedule;
    }
} // namespace

/** @brief Tests that the warm-up rises linearly from zero towards the base rate. */
TEST(Small_WSDSchedule, TheWarmupIsLinear)
{
    const WSDSchedule schedule = make_schedule(DecayShape::Linear);

    EXPECT_NEAR(schedule.rate_at(0), 0.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(5), 0.5, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(9), 0.9, K_RATE_TOLERANCE);
}

/** @brief Tests that the rate is the base rate from the end of the warm-up to the decay. */
TEST(Small_WSDSchedule, TheStableStretchHoldsTheBaseRate)
{
    const WSDSchedule schedule = make_schedule(DecayShape::Cosine);

    EXPECT_EQ(schedule.rate_at(10), 1.0);
    EXPECT_EQ(schedule.rate_at(29), 1.0);
}

/** @brief Tests that the first update of the decay still has the base rate. */
TEST(Small_WSDSchedule, TheDecayStartsFromTheBaseRate)
{
    const WSDSchedule schedule = make_schedule(DecayShape::Cosine);

    EXPECT_NEAR(schedule.rate_at(30), 1.0, K_RATE_TOLERANCE);
    EXPECT_LT(schedule.rate_at(31), 1.0);
}

/** @brief Tests a linear decay at its quarter, half and three quarters. */
TEST(Small_WSDSchedule, ALinearDecayFallsInEqualSteps)
{
    const WSDSchedule schedule = make_schedule(DecayShape::Linear);

    EXPECT_NEAR(schedule.rate_at(40), 0.8, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(50), 0.6, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(60), 0.4, K_RATE_TOLERANCE);
}

/** @brief Tests a cosine decay at its quarter, half and three quarters, against the cosine. */
TEST(Small_WSDSchedule, ACosineDecayFollowsHalfACosine)
{
    const WSDSchedule schedule = make_schedule(DecayShape::Cosine);

    EXPECT_NEAR(schedule.rate_at(40), 0.2 + 0.8 * 0.5 * (1.0 + K_HALF_ROOT_TWO),
                K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(50), 0.6, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(60), 0.2 + 0.8 * 0.5 * (1.0 - K_HALF_ROOT_TWO),
                K_RATE_TOLERANCE);
}

/** @brief Tests a square-root decay where the root of its progress is a short fraction. */
TEST(Small_WSDSchedule, ASqrtDecayFallsByTheRootOfItsProgress)
{
    WSDSchedule schedule = make_schedule(DecayShape::Sqrt);
    schedule.decay_iterations = 400;

    // The roots of 1/16, 1/4 and 9/16 are 1/4, 1/2 and 3/4.
    EXPECT_NEAR(schedule.rate_at(55), 0.2 + 0.8 * 0.75, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(130), 0.2 + 0.8 * 0.5, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(255), 0.2 + 0.8 * 0.25, K_RATE_TOLERANCE);
}

/** @brief Tests that the rate is the final one from the end of the decay on. */
TEST(Small_WSDSchedule, TheRateStaysAtTheFinalOne)
{
    const WSDSchedule schedule = make_schedule(DecayShape::Sqrt);

    EXPECT_EQ(schedule.rate_at(70), 0.2);
    EXPECT_EQ(schedule.rate_at(1000000), 0.2);
}

/** @brief Tests that a schedule with no warm-up and no stable stretch decays from update 0. */
TEST(Small_WSDSchedule, WithoutAWarmupOrAStableStretchTheDecayStartsAtOnce)
{
    WSDSchedule schedule = make_schedule(DecayShape::Linear);
    schedule.warmup_iterations = 0;
    schedule.stable_iterations = 0;

    SA_EXPECT_OK(validate_wsd_schedule(schedule));
    EXPECT_NEAR(schedule.rate_at(0), 1.0, K_RATE_TOLERANCE);
    EXPECT_NEAR(schedule.rate_at(20), 0.6, K_RATE_TOLERANCE);
    EXPECT_EQ(schedule.rate_at(40), 0.2);
}

/** @brief Tests the word each shape is spelled with. */
TEST(Small_WSDSchedule, EachShapeHasItsName)
{
    EXPECT_STREQ(decay_shape_name(DecayShape::Linear), "linear");
    EXPECT_STREQ(decay_shape_name(DecayShape::Cosine), "cosine");
    EXPECT_STREQ(decay_shape_name(DecayShape::Sqrt), "sqrt");
}

/** @brief Tests the line a schedule prints for a run. */
TEST(Small_WSDSchedule, TheLineNamesTheThreePhases)
{
    WSDSchedule schedule = make_schedule(DecayShape::Cosine);
    schedule.base_rate = 0.5;
    schedule.final_rate = 0.25;

    EXPECT_EQ(schedule.describe(), "scheduled from 0.5, 10 warm-up iterations, 20 stable, "
                                   "cosine decay to 0.25 over 40");
}

/** @brief Tests that a negative iteration stops the process. */
TEST(Medium_WSDScheduleFatal, ANegativeIterationIsFatal)
{
    const WSDSchedule schedule = make_schedule(DecayShape::Linear);

    SA_EXPECT_FATAL(static_cast<void>(schedule.rate_at(-1)), "iteration 0 or later");
}

/** @brief Tests each value the check refuses. */
TEST(Small_WSDSchedule, TheCheckRefusesWhatRateAtCannotUse)
{
    WSDSchedule negative_warmup = make_schedule(DecayShape::Linear);
    negative_warmup.warmup_iterations = -1;
    SA_EXPECT_FAILURE(validate_wsd_schedule(negative_warmup), StatusCode::InvalidDescription,
                      "warm-up", "negative");

    WSDSchedule negative_stable = make_schedule(DecayShape::Linear);
    negative_stable.stable_iterations = -1;
    SA_EXPECT_FAILURE(validate_wsd_schedule(negative_stable), StatusCode::InvalidDescription,
                      "stable stretch of -1", "negative");

    WSDSchedule no_decay = make_schedule(DecayShape::Linear);
    no_decay.decay_iterations = 0;
    SA_EXPECT_FAILURE(validate_wsd_schedule(no_decay), StatusCode::InvalidDescription,
                      "decay of 0 iterations", "at least one");

    WSDSchedule negative_final = make_schedule(DecayShape::Linear);
    negative_final.final_rate = -0.1;
    SA_EXPECT_FAILURE(validate_wsd_schedule(negative_final), StatusCode::InvalidDescription,
                      "final rate", "negative");

    WSDSchedule rising = make_schedule(DecayShape::Linear);
    rising.final_rate = 2.0;
    SA_EXPECT_FAILURE(validate_wsd_schedule(rising), StatusCode::InvalidDescription,
                      "above the base rate", "wsd schedule");
}
