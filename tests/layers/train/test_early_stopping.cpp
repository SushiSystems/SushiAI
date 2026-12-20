/**************************************************************************/
/* test_early_stopping.cpp                                                */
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
 * @file test_early_stopping.cpp
 * @brief Tests EarlyStopping: its count of stale observations and the scalars it keeps.
 * @author Mustafa Garip
 * @see tests/layers/train/test_early_stopping.md
 */

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/train/early_stopping.hpp>
#include <SushiAI/train/metric_goal.hpp>

using namespace SushiAI;
using Train::EarlyStopping;
using Train::EarlyStoppingOptions;

namespace
{
    /** @brief Returns options that wait @p patience observations under @p goal. */
    EarlyStoppingOptions options_of(std::int64_t patience,
                                    Train::MetricGoal goal = Train::MetricGoal::Minimise,
                                    double min_delta = 0.0)
    {
        EarlyStoppingOptions options;
        options.goal = goal;
        options.patience = patience;
        options.min_delta = min_delta;
        return options;
    }

    /** @brief Views the scalars of @p state. */
    SushiRuntime::span<const Optim::StateScalar> scalars_of(const Optim::RunState& state)
    {
        return SushiRuntime::span<const Optim::StateScalar>(state.scalars.data(),
                                                            state.scalars.size());
    }
} // namespace

/** @brief Tests that a counter that has observed nothing has no best value and does not stop. */
TEST(Small_EarlyStopping, AFreshCounterHasNoBestAndDoesNotStop)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<EarlyStopping> stopping,
                            EarlyStopping::make(options_of(2)));

    EXPECT_FALSE(stopping->best().has_value());
    EXPECT_EQ(stopping->stale(), 0);
    EXPECT_FALSE(stopping->should_stop());
}

/** @brief Tests that a better value is reported as the best and clears the stale count. */
TEST(Small_EarlyStopping, ABetterValueIsTheBestAndClearsTheStaleCount)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<EarlyStopping> stopping,
                            EarlyStopping::make(options_of(3)));

    const bool first = stopping->observe(1.0);
    const bool worse = stopping->observe(1.5);
    const bool better = stopping->observe(0.5);

    EXPECT_TRUE(first);
    EXPECT_FALSE(worse);
    EXPECT_TRUE(better);
    EXPECT_EQ(stopping->stale(), 0);
    EXPECT_DOUBLE_EQ(stopping->best().value_or(0.0), 0.5);
}

/** @brief Tests that the run stops once patience observations pass without a better value. */
TEST(Small_EarlyStopping, PatienceObservationsWithoutABestStopTheRun)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<EarlyStopping> stopping,
                            EarlyStopping::make(options_of(2)));

    (void)stopping->observe(1.0);
    (void)stopping->observe(1.0);
    const bool stops_after_one = stopping->should_stop();
    (void)stopping->observe(2.0);

    EXPECT_FALSE(stops_after_one);
    EXPECT_EQ(stopping->stale(), 2);
    EXPECT_TRUE(stopping->should_stop());
}

/** @brief Tests that a value inside the margin counts as stale. */
TEST(Small_EarlyStopping, AValueInsideTheMarginIsStale)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<EarlyStopping> stopping,
                            EarlyStopping::make(
                                options_of(1, Train::MetricGoal::Minimise, 0.1)));

    (void)stopping->observe(1.0);
    const bool improved = stopping->observe(0.95);

    EXPECT_FALSE(improved);
    EXPECT_TRUE(stopping->should_stop());
    EXPECT_DOUBLE_EQ(stopping->best().value_or(0.0), 1.0);
}

/** @brief Tests that a larger value is the better one under Maximise. */
TEST(Small_EarlyStopping, ALargerValueIsBetterUnderMaximise)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<EarlyStopping> stopping,
                            EarlyStopping::make(options_of(2, Train::MetricGoal::Maximise)));

    (void)stopping->observe(0.7);
    const bool improved = stopping->observe(0.9);

    EXPECT_TRUE(improved);
    EXPECT_DOUBLE_EQ(stopping->best().value_or(0.0), 0.9);
}

/** @brief Tests that a value that is no number counts as stale and is never the best. */
TEST(Small_EarlyStopping, AValueThatIsNotFiniteIsStale)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<EarlyStopping> stopping,
                            EarlyStopping::make(options_of(1)));

    const bool improved = stopping->observe(std::numeric_limits<double>::quiet_NaN());

    EXPECT_FALSE(improved);
    EXPECT_FALSE(stopping->best().has_value());
    EXPECT_TRUE(stopping->should_stop());
}

/** @brief Tests that the scalars one counter lists put another in the same place. */
TEST(Small_EarlyStopping, TheKeptScalarsRestoreTheCount)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<EarlyStopping> saved,
                            EarlyStopping::make(options_of(3)));
    (void)saved->observe(1.0);
    (void)saved->observe(2.0);
    (void)saved->observe(3.0);
    Optim::RunState state;
    SA_EXPECT_OK(saved->append_run_state(state));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<EarlyStopping> resumed,
                            EarlyStopping::make(options_of(3)));

    SA_EXPECT_OK(resumed->restore_run_scalars(scalars_of(state)));
    const bool stops_before = resumed->should_stop();
    (void)resumed->observe(4.0);

    EXPECT_FALSE(stops_before);
    EXPECT_EQ(state.scalars.size(), 3u);
    EXPECT_DOUBLE_EQ(resumed->best().value_or(0.0), 1.0);
    EXPECT_TRUE(resumed->should_stop());
}

/** @brief Tests that a run state without the scalars is refused with the key that keeps them. */
TEST(Small_EarlyStopping, ARunStateWithoutItsScalarsIsRefused)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<EarlyStopping> stopping,
                            EarlyStopping::make(options_of(3)));
    const Optim::RunState empty;

    SA_EXPECT_FAILURE(stopping->restore_run_scalars(scalars_of(empty)),
                      StatusCode::Incompatible, "early_stopping.best", "'early_stopping'");
}

/** @brief Tests that a patience below one is refused. */
TEST(Small_EarlyStopping, APatienceBelowOneIsRefused)
{
    SA_EXPECT_FAILURE(EarlyStopping::make(options_of(0)), StatusCode::InvalidDescription,
                      "'patience'", "0");
}

/** @brief Tests that a negative margin is refused. */
TEST(Small_EarlyStopping, ANegativeMarginIsRefused)
{
    SA_EXPECT_FAILURE(EarlyStopping::make(options_of(1, Train::MetricGoal::Minimise, -0.5)),
                      StatusCode::InvalidDescription, "'min_delta'", "-0.5");
}
