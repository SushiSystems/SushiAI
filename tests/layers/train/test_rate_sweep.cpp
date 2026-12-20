/**************************************************************************/
/* test_rate_sweep.cpp                                                    */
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
 * @file test_rate_sweep.cpp
 * @brief Tests the options of a range test and the rate of each of its steps.
 * @author Mustafa Garip
 * @see tests/layers/train/test_rate_sweep.md
 */

#include <cstdint>
#include <limits>
#include <string>

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/rate_sweep.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
using Train::RateSweepOptions;

namespace
{
    /** @brief Holds the first rate of quartered_sweep(), 2^-8. */
    constexpr double K_FIRST_RATE = 0.00390625;

    /**
     * @brief Bounds the error of a middle rate: a power within one unit in the last place,
     *        which is two unit roundoffs, and its product with the first rate within one more.
     */
    constexpr double K_RATE_TOLERANCE = 4.0 * TestSupport::unit_roundoff<double>();

    /** @brief Returns a sweep of five steps from 2^-8 to 1, whose ratio has exact fourth roots. */
    RateSweepOptions quartered_sweep()
    {
        RateSweepOptions options;
        options.min_rate = K_FIRST_RATE;
        options.max_rate = 1.0;
        options.steps = 5;
        return options;
    }

    /** @brief Names a step of quartered_sweep() and the rate worked by hand for it. */
    struct RateRow
    {
        const char* name;  /**< What the row is called in a test's name. */
        std::int64_t step; /**< The step. */
        double rate;       /**< 2^-8 times 256 to the power step / 4. */
    };

    /** @brief Provides the rows of the rates. */
    class Small_RateSweepRate : public ::testing::TestWithParam<RateRow>
    {

    };

    /** @brief Returns the name of a rate row. */
    std::string rate_row_name(const ::testing::TestParamInfo<RateRow>& info)
    {
        return info.param.name;
    }

    /** @brief Names one option outside its range and what the refusal says. */
    struct RefusalRow
    {
        const char* name;                  /**< What the row is called in a test's name. */
        void (*change)(RateSweepOptions&); /**< Changes one option of the defaults. */
        const char* key;                   /**< The option the refusal names. */
    };

    /** @brief Provides the rows of the refusals. */
    class Small_RateSweepOptions : public ::testing::TestWithParam<RefusalRow>
    {

    };

    /** @brief Returns the name of a refusal row. */
    std::string refusal_row_name(const ::testing::TestParamInfo<RefusalRow>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that the defaults are the sweep the design states and pass the check. */
TEST(Small_RateSweep, TheDefaultsSweepFromATenMillionthToTenInAHundredSteps)
{
    const RateSweepOptions options;

    EXPECT_EQ(options.min_rate, 1e-7);
    EXPECT_EQ(options.max_rate, 10.0);
    EXPECT_EQ(options.steps, 100);
    EXPECT_EQ(options.stop_factor, 4.0);
    SA_EXPECT_OK(Train::check_rate_sweep(options));
}

/** @brief Tests that the first step runs at the first rate and the last at the last, exactly. */
TEST(Small_RateSweep, TheEndsOfTheSweepAreTheRatesStated)
{
    RateSweepOptions options;
    options.min_rate = 3e-5;
    options.max_rate = 0.7;
    options.steps = 7;

    EXPECT_EQ(Train::sweep_rate_at(options, 0), 3e-5);
    EXPECT_EQ(Train::sweep_rate_at(options, 6), 0.7);
}

/** @brief Tests that a step runs at the first rate times the ratio to the power of its share. */
TEST_P(Small_RateSweepRate, AStepRunsAtTheGeometricRateOfItsShare)
{
    const RateRow& row = GetParam();

    const double rate = Train::sweep_rate_at(quartered_sweep(), row.step);

    EXPECT_NEAR(rate, row.rate, K_RATE_TOLERANCE * row.rate);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_RateSweepRate,
                         ::testing::Values(RateRow{"First", 0, 0.00390625},
                                           RateRow{"FirstQuarter", 1, 0.015625},
                                           RateRow{"Half", 2, 0.0625},
                                           RateRow{"ThirdQuarter", 3, 0.25},
                                           RateRow{"Last", 4, 1.0}),
                         rate_row_name);

/** @brief Tests that an option outside its range is refused by name. */
TEST_P(Small_RateSweepOptions, AnOptionOutsideItsRangeIsRefused)
{
    RateSweepOptions options;
    GetParam().change(options);

    SA_EXPECT_FAILURE(Train::check_rate_sweep(options), StatusCode::InvalidDescription,
                      GetParam().key);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_RateSweepOptions,
    ::testing::Values(
        RefusalRow{"AFirstRateOfZero", [](RateSweepOptions& options) { options.min_rate = 0.0; },
                   "'min_rate' is 0"},
        RefusalRow{"AFirstRateThatIsNoNumber",
                   [](RateSweepOptions& options)
                   {
                       options.min_rate = std::numeric_limits<double>::quiet_NaN();
                   },
                   "'min_rate'"},
        RefusalRow{"ALastRateAtTheFirst",
                   [](RateSweepOptions& options) { options.max_rate = options.min_rate; },
                   "'max_rate'"},
        RefusalRow{"ALastRateWithoutEnd",
                   [](RateSweepOptions& options)
                   {
                       options.max_rate = std::numeric_limits<double>::infinity();
                   },
                   "'max_rate'"},
        RefusalRow{"OneStep", [](RateSweepOptions& options) { options.steps = 1; },
                   "'steps' is 1"},
        RefusalRow{"ASmoothingOfOne", [](RateSweepOptions& options) { options.smoothing = 1.0; },
                   "'smoothing' is 1"},
        RefusalRow{"ANegativeSmoothing",
                   [](RateSweepOptions& options) { options.smoothing = -0.25; },
                   "'smoothing' is -0.25"},
        RefusalRow{"AStopFactorOfOne",
                   [](RateSweepOptions& options) { options.stop_factor = 1.0; },
                   "'stop_factor' is 1"}),
    refusal_row_name);

/** @brief Tests that a sweep of two steps and no smoothing is accepted. */
TEST(Small_RateSweep, TheSmallestSweepIsAccepted)
{
    RateSweepOptions options;
    options.steps = 2;
    options.smoothing = 0.0;

    SA_EXPECT_OK(Train::check_rate_sweep(options));
}

/** @brief Tests that a step outside the sweep stops the process. */
TEST(Medium_RateSweepFatal, AStepOutsideTheSweepIsFatal)
{
    SA_EXPECT_FATAL((void)Train::sweep_rate_at(quartered_sweep(), 5), "5 steps", "step 5");
    SA_EXPECT_FATAL((void)Train::sweep_rate_at(quartered_sweep(), -1), "step -1");
}
