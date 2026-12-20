/**************************************************************************/
/* test_metric_mean.cpp                                                   */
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
 * @file test_metric_mean.cpp
 * @brief Tests MetricMean: the mean of the loss and of each metric over the steps of an epoch.
 * @author Mustafa Garip
 * @see tests/layers/train/test_metric_mean.md
 */

#include <array>
#include <cstddef>
#include <string_view>

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/metric_mean.hpp>
#include <SushiAI/train/metrics.hpp>

using namespace SushiAI;
using Train::Metric;
using Train::MetricMean;
using Train::Metrics;

namespace
{
    /** @brief Returns a set holding the one metric @p metric. */
    Metrics one_metric(const Metric& metric)
    {
        Metrics metrics;
        SA_EXPECT_OK(metrics.add(metric));
        return metrics;
    }
} // namespace

/** @brief Tests that a mean that has taken no step counts none and holds no metric. */
TEST(Small_MetricMean, AFreshMeanHoldsNoStep)
{
    const MetricMean mean;

    EXPECT_EQ(mean.count(), 0u);
    EXPECT_DOUBLE_EQ(mean.loss(), 0.0);
    EXPECT_TRUE(mean.metrics().all().empty());
}

/** @brief Tests that the loss is the arithmetic mean of the losses of the steps. */
TEST(Small_MetricMean, TheLossIsTheMeanOfTheSteps)
{
    MetricMean mean;

    SA_EXPECT_OK(mean.add(1.0, Metrics()));
    SA_EXPECT_OK(mean.add(3.0, Metrics()));

    EXPECT_EQ(mean.count(), 2u);
    EXPECT_DOUBLE_EQ(mean.loss(), 2.0);
}

/** @brief Tests that a metric is averaged over the steps that measured it, not over all. */
TEST(Small_MetricMean, AMetricIsAveragedOverTheStepsThatMeasuredIt)
{
    MetricMean mean;

    SA_EXPECT_OK(mean.add(1.0, one_metric(Metric{"accuracy", 0.5, true})));
    SA_EXPECT_OK(mean.add(1.0, Metrics()));
    SA_EXPECT_OK(mean.add(1.0, one_metric(Metric{"accuracy", 1.0, true})));

    EXPECT_DOUBLE_EQ(mean.metrics().value_or("accuracy", -1.0), 0.75);
}

/** @brief Tests that a mean keeps whether its metric reads as a percentage. */
TEST(Small_MetricMean, TheFractionFlagIsKept)
{
    MetricMean mean;
    SA_EXPECT_OK(mean.add(1.0, one_metric(Metric{"accuracy", 0.5, true})));

    const Metrics means = mean.metrics();

    ASSERT_NE(means.find("accuracy"), nullptr);
    EXPECT_TRUE(means.find("accuracy")->is_fraction);
}

/** @brief Tests that the means come in the order their metrics first arrived. */
TEST(Small_MetricMean, TheMetricsKeepTheOrderTheyFirstCameIn)
{
    MetricMean mean;
    SA_EXPECT_OK(mean.add(1.0, one_metric(Metric{"recall", 0.2, true})));
    SA_EXPECT_OK(mean.add(1.0, one_metric(Metric{"accuracy", 0.4, true})));

    const Metrics means = mean.metrics();

    ASSERT_EQ(means.all().size(), 2u);
    EXPECT_EQ(means.all()[0].name, "recall");
    EXPECT_EQ(means.all()[1].name, "accuracy");
}

/** @brief Tests that reset forgets the steps and the metrics. */
TEST(Small_MetricMean, ResetForgetsEveryStep)
{
    MetricMean mean;
    SA_EXPECT_OK(mean.add(5.0, one_metric(Metric{"accuracy", 0.5, true})));

    mean.reset();

    EXPECT_EQ(mean.count(), 0u);
    EXPECT_DOUBLE_EQ(mean.loss(), 0.0);
    EXPECT_TRUE(mean.metrics().all().empty());
}

/** @brief Tests that a metric name beyond the capacity of a set is refused. */
TEST(Small_MetricMean, AMetricNameBeyondTheCapacityIsRefused)
{
    constexpr std::array<std::string_view, Train::K_METRIC_CAPACITY> names = {
        "m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7"};
    Metrics full;
    for (const std::string_view name : names)
        SA_EXPECT_OK(full.add(Metric{name, 1.0, false}));
    MetricMean mean;
    SA_EXPECT_OK(mean.add(1.0, full));

    SA_EXPECT_FAILURE(mean.add(1.0, one_metric(Metric{"m8", 1.0, false})),
                      StatusCode::InvalidDescription, "8 of the 8");
    EXPECT_EQ(mean.count(), 1u);
}
