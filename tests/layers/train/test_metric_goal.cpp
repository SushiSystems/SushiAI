/**************************************************************************/
/* test_metric_goal.cpp                                                   */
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
 * @file test_metric_goal.cpp
 * @brief Tests the spelling of a metric goal and the comparison of two values under one.
 * @author Mustafa Garip
 * @see tests/layers/train/test_metric_goal.md
 */

#include <limits>

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/metric_goal.hpp>

using namespace SushiAI;
using Train::MetricGoal;

namespace
{
    /** @brief Holds a value that is no number. */
    constexpr double K_NAN = std::numeric_limits<double>::quiet_NaN();
} // namespace

/** @brief Tests that "min" names the goal of a value that gets better as it falls. */
TEST(Small_MetricGoal, MinIsReadAsMinimise)
{
    SA_ASSERT_OK_AND_ASSIGN(const MetricGoal goal, Train::parse_metric_goal("min"));

    EXPECT_EQ(goal, MetricGoal::Minimise);
}

/** @brief Tests that "max" names the goal of a value that gets better as it rises. */
TEST(Small_MetricGoal, MaxIsReadAsMaximise)
{
    SA_ASSERT_OK_AND_ASSIGN(const MetricGoal goal, Train::parse_metric_goal("max"));

    EXPECT_EQ(goal, MetricGoal::Maximise);
}

/** @brief Tests that another spelling is refused with both spellings in the message. */
TEST(Small_MetricGoal, AnotherSpellingIsRefusedWithBothSpellings)
{
    SA_EXPECT_FAILURE(Train::parse_metric_goal("lower"), StatusCode::InvalidDescription,
                      "'lower'", "'min'", "'max'");
}

/** @brief Tests that a smaller value improves on a larger one under Minimise. */
TEST(Small_MetricGoal, ASmallerValueImprovesUnderMinimise)
{
    EXPECT_TRUE(Train::improves(MetricGoal::Minimise, 0.4, 0.5, 0.0));
    EXPECT_FALSE(Train::improves(MetricGoal::Minimise, 0.6, 0.5, 0.0));
}

/** @brief Tests that a larger value improves on a smaller one under Maximise. */
TEST(Small_MetricGoal, ALargerValueImprovesUnderMaximise)
{
    EXPECT_TRUE(Train::improves(MetricGoal::Maximise, 0.6, 0.5, 0.0));
    EXPECT_FALSE(Train::improves(MetricGoal::Maximise, 0.4, 0.5, 0.0));
}

/** @brief Tests that an equal value is no improvement under either goal. */
TEST(Small_MetricGoal, AnEqualValueIsNoImprovement)
{
    EXPECT_FALSE(Train::improves(MetricGoal::Minimise, 0.5, 0.5, 0.0));
    EXPECT_FALSE(Train::improves(MetricGoal::Maximise, 0.5, 0.5, 0.0));
}

/** @brief Tests that a value must beat the best one by more than the margin. */
TEST(Small_MetricGoal, AValueInsideTheMarginIsNoImprovement)
{
    EXPECT_FALSE(Train::improves(MetricGoal::Minimise, 0.45, 0.5, 0.1));
    EXPECT_TRUE(Train::improves(MetricGoal::Minimise, 0.35, 0.5, 0.1));
    EXPECT_FALSE(Train::improves(MetricGoal::Maximise, 0.55, 0.5, 0.1));
    EXPECT_TRUE(Train::improves(MetricGoal::Maximise, 0.65, 0.5, 0.1));
}

/** @brief Tests that a value that is no number never improves. */
TEST(Small_MetricGoal, ACandidateThatIsNotFiniteNeverImproves)
{
    EXPECT_FALSE(Train::improves(MetricGoal::Minimise, K_NAN, 0.5, 0.0));
    EXPECT_FALSE(Train::improves(MetricGoal::Maximise,
                                 std::numeric_limits<double>::infinity(), 0.5, 0.0));
}

/** @brief Tests that a finite value improves on a best that is no number. */
TEST(Small_MetricGoal, AFiniteCandidateImprovesOnABestThatIsNotFinite)
{
    EXPECT_TRUE(Train::improves(MetricGoal::Minimise, 7.0, K_NAN, 0.0));
    EXPECT_TRUE(Train::improves(MetricGoal::Maximise, -7.0, K_NAN, 0.0));
}
