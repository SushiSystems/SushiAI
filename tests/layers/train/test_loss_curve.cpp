/**************************************************************************/
/* test_loss_curve.cpp                                                    */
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
 * @file test_loss_curve.cpp
 * @brief Tests the smoothing of a range test's loss and the rate its points suggest.
 * @author Mustafa Garip
 * @see tests/layers/train/test_loss_curve.md
 */

#include <cstddef>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/loss_curve.hpp>

using namespace SushiAI;
using Train::LossSmoother;
using Train::RateSuggestion;
using Train::SweepPoint;

namespace
{
    /** @brief Returns the points of @p rates whose smoothed loss, and loss, is @p smoothed. */
    std::vector<SweepPoint> points_of(const std::vector<double>& rates,
                                      const std::vector<double>& smoothed)
    {
        std::vector<SweepPoint> points;

        for (std::size_t index = 0; index < rates.size(); ++index)
            points.push_back(SweepPoint{rates[index], smoothed[index], smoothed[index]});

        return points;
    }

    /** @brief Returns a view of @p points. */
    SushiRuntime::span<const SweepPoint> span_of(const std::vector<SweepPoint>& points)
    {
        return SushiRuntime::span<const SweepPoint>(points.data(), points.size());
    }
} // namespace

/** @brief Tests that the first loss comes back as it went in. */
TEST(Small_LossSmoother, TheFirstLossIsItsOwnAverage)
{
    LossSmoother smoother(0.5);

    EXPECT_DOUBLE_EQ(smoother.add(4.0), 4.0);
}

/** @brief Tests that a later loss is averaged with the weights of the decay, corrected. */
TEST(Small_LossSmoother, ALaterLossIsAveragedWithTheWeightsOfTheDecay)
{
    LossSmoother smoother(0.5);
    (void)smoother.add(4.0);

    const double second = smoother.add(2.0);
    const double third = smoother.add(8.0);

    EXPECT_DOUBLE_EQ(second, 2.0 / 0.75);
    EXPECT_DOUBLE_EQ(third, 5.0 / 0.875);
}

/** @brief Tests that a decay of zero returns every loss as it is. */
TEST(Small_LossSmoother, ADecayOfZeroReturnsEveryLoss)
{
    LossSmoother smoother(0.0);
    (void)smoother.add(4.0);

    EXPECT_DOUBLE_EQ(smoother.add(7.0), 7.0);
}

/** @brief Tests that the lowest point is the first of those with the lowest smoothed loss. */
TEST(Small_LossCurve, TheLowestPointIsTheFirstOfEquals)
{
    const std::vector<SweepPoint> points =
        points_of({1.0, 2.0, 4.0, 8.0}, {5.0, 3.0, 3.0, 6.0});

    EXPECT_EQ(Train::lowest_point(span_of(points)), 1u);
}

/** @brief Tests that the steepest point is where the smoothed loss falls most per log rate. */
TEST(Small_LossCurve, TheSteepestPointStartsTheLargestFallOverEvenRates)
{
    const std::vector<SweepPoint> points =
        points_of({1.0, 10.0, 100.0, 1000.0}, {10.0, 9.0, 5.0, 4.0});

    const std::optional<std::size_t> steepest = Train::steepest_point(span_of(points));

    ASSERT_TRUE(steepest.has_value());
    EXPECT_EQ(*steepest, 1u);
}

/** @brief Tests that a fall is measured per unit of the logarithm of the rate. */
TEST(Small_LossCurve, AFallIsMeasuredPerLogarithmOfTheRate)
{
    const std::vector<SweepPoint> points = points_of({1.0, 2.0, 16.0}, {10.0, 8.0, 3.0});

    const std::optional<std::size_t> steepest = Train::steepest_point(span_of(points));

    ASSERT_TRUE(steepest.has_value());
    EXPECT_EQ(*steepest, 0u);
}

/** @brief Tests that a steeper fall behind the lowest point is passed over. */
TEST(Small_LossCurve, AFallBehindTheLowestPointIsPassedOver)
{
    const std::vector<SweepPoint> points =
        points_of({1.0, 2.0, 4.0, 8.0, 16.0}, {10.0, 9.0, 1.0, 50.0, 2.0});

    const std::optional<std::size_t> steepest = Train::steepest_point(span_of(points));

    ASSERT_TRUE(steepest.has_value());
    EXPECT_EQ(*steepest, 1u);
}

/** @brief Tests that a loss that only rises has no steepest point. */
TEST(Small_LossCurve, ALossThatOnlyRisesHasNoSteepestPoint)
{
    const std::vector<SweepPoint> points = points_of({1.0, 2.0, 4.0}, {1.0, 2.0, 3.0});

    EXPECT_FALSE(Train::steepest_point(span_of(points)).has_value());
    EXPECT_FALSE(Train::steepest_point(SushiRuntime::span<const SweepPoint>()).has_value());
}

/** @brief Tests that the suggestion is the steepest rate when it is below a tenth of the lowest. */
TEST(Small_LossCurve, TheSuggestionIsTheSteepestRateBelowATenthOfTheLowest)
{
    const std::vector<SweepPoint> points =
        points_of({1.0, 10.0, 100.0, 1000.0}, {10.0, 9.0, 5.0, 4.0});

    SA_ASSERT_OK_AND_ASSIGN(const RateSuggestion suggestion,
                            Train::suggest_rate(span_of(points)));

    EXPECT_EQ(suggestion.steepest_rate, 10.0);
    EXPECT_EQ(suggestion.lowest_rate, 1000.0);
    EXPECT_EQ(suggestion.base_rate, 10.0);
}

/** @brief Tests that the suggestion is a tenth of the lowest rate when the steepest is above it. */
TEST(Small_LossCurve, TheSuggestionIsATenthOfTheLowestRateBelowTheSteepest)
{
    const std::vector<SweepPoint> points = points_of({1.0, 2.0, 4.0}, {10.0, 9.9, 2.0});

    SA_ASSERT_OK_AND_ASSIGN(const RateSuggestion suggestion,
                            Train::suggest_rate(span_of(points)));

    EXPECT_EQ(suggestion.steepest_rate, 2.0);
    EXPECT_EQ(suggestion.lowest_rate, 4.0);
    EXPECT_DOUBLE_EQ(suggestion.base_rate, 0.4);
}

/** @brief Tests that fewer than three points suggest no rate. */
TEST(Small_LossCurve, FewerThanThreePointsSuggestNoRate)
{
    const std::vector<SweepPoint> points = points_of({1.0, 2.0}, {3.0, 1.0});

    SA_EXPECT_FAILURE(Train::suggest_rate(span_of(points)), StatusCode::InvalidDescription,
                      "2 step(s)", "three or more");
}

/** @brief Tests that a loss that never falls suggests no rate and names the first rate. */
TEST(Small_LossCurve, ALossThatNeverFallsSuggestsNoRate)
{
    const std::vector<SweepPoint> points = points_of({0.5, 2.0, 4.0}, {1.0, 2.0, 3.0});

    SA_EXPECT_FAILURE(Train::suggest_rate(span_of(points)), StatusCode::InvalidDescription,
                      "never fell", "lower 'min_rate' than 0.5");
}

/** @brief Tests that the lowest point of no point stops the process. */
TEST(Medium_LossCurveFatal, TheLowestPointOfNoPointIsFatal)
{
    SA_EXPECT_FATAL((void)Train::lowest_point(SushiRuntime::span<const SweepPoint>()),
                    "without points");
}
