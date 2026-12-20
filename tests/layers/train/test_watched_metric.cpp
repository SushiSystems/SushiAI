/**************************************************************************/
/* test_watched_metric.cpp                                                */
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
 * @file test_watched_metric.cpp
 * @brief Tests the value an early stopping or a checkpoint policy reads from an epoch.
 * @author Mustafa Garip
 * @see tests/layers/train/test_watched_metric.md
 */

#include <array>
#include <optional>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/watched_metric.hpp>

using namespace SushiAI;
using Train::EpochMetrics;
using Train::Metric;
using Train::MetricSplit;
using Train::WatchedMetric;

namespace
{
    /** @brief Lists the metrics the objective of the cases measures. */
    constexpr std::array<std::string_view, 2> K_NAMES = {"accuracy", "f1"};

    /** @brief Holds what the training split of the epoch measured. */
    constexpr std::array<Metric, 2> K_TRAINED = {Metric{"accuracy", 0.5, true},
                                                 Metric{"f1", 0.25, true}};

    /** @brief Holds what the validation split of the epoch measured. */
    constexpr std::array<Metric, 1> K_VALIDATED = {Metric{"accuracy", 0.75, true}};

    /** @brief Views K_NAMES. */
    SushiRuntime::span<const std::string_view> names()
    {
        return SushiRuntime::span<const std::string_view>(K_NAMES.data(), K_NAMES.size());
    }

    /** @brief Returns @p name read from @p split. */
    WatchedMetric watched(std::string_view name, MetricSplit split)
    {
        WatchedMetric metric;
        metric.name = std::string(name);
        metric.split = split;
        return metric;
    }

    /** @brief Returns an epoch with a training loss of 2 and, if asked, a validation split. */
    EpochMetrics epoch_metrics(bool validated)
    {
        EpochMetrics epoch;
        epoch.epoch = 1;
        epoch.updates = 4;
        epoch.train_loss = 2.0;
        epoch.train = SushiRuntime::span<const Metric>(K_TRAINED.data(), K_TRAINED.size());
        if (validated)
            epoch.validation =
                SushiRuntime::span<const Metric>(K_VALIDATED.data(), K_VALIDATED.size());

        return epoch;
    }
} // namespace

/** @brief Tests that a split is named as a record of it is. */
TEST(Small_WatchedMetric, ASplitIsNamedAsItsRecordIs)
{
    EXPECT_EQ(Train::split_name(MetricSplit::Train), "train");
    EXPECT_EQ(Train::split_name(MetricSplit::Validation), "validation");
}

/** @brief Tests that the default watched metric is the loss of the training split. */
TEST(Small_WatchedMetric, TheDefaultIsTheTrainingLoss)
{
    const WatchedMetric metric;

    EXPECT_EQ(metric.name, "loss");
    EXPECT_EQ(metric.split, MetricSplit::Train);
}

/** @brief Tests that the training loss can be watched whatever the objective measures. */
TEST(Small_WatchedMetric, TheTrainingLossIsAccepted)
{
    SA_EXPECT_OK(Train::check_watched_metric(watched("loss", MetricSplit::Train), {}, false));
}

/** @brief Tests that a metric the objective measures can be watched in either split. */
TEST(Small_WatchedMetric, AMeasuredMetricIsAcceptedInEitherSplit)
{
    SA_EXPECT_OK(
        Train::check_watched_metric(watched("f1", MetricSplit::Train), names(), false));
    SA_EXPECT_OK(
        Train::check_watched_metric(watched("f1", MetricSplit::Validation), names(), true));
}

/** @brief Tests that the validation split of a run without one is refused. */
TEST(Small_WatchedMetric, TheValidationSplitOfARunWithoutOneIsRefused)
{
    SA_EXPECT_FAILURE(
        Train::check_watched_metric(watched("f1", MetricSplit::Validation), names(), false),
        StatusCode::InvalidDescription, "'f1'", "'validation'", "'split'");
}

/** @brief Tests that the loss of the validation split, which measures none, is refused. */
TEST(Small_WatchedMetric, TheLossOfTheValidationSplitIsRefused)
{
    SA_EXPECT_FAILURE(
        Train::check_watched_metric(watched("loss", MetricSplit::Validation), names(), true),
        StatusCode::InvalidDescription, "no loss", "'accuracy'", "'f1'");
}

/** @brief Tests that a name the objective does not measure is refused with those it does. */
TEST(Small_WatchedMetric, ANameTheObjectiveDoesNotMeasureIsRefused)
{
    SA_EXPECT_FAILURE(
        Train::check_watched_metric(watched("recall", MetricSplit::Train), names(), false),
        StatusCode::InvalidDescription, "'recall'", "'accuracy'", "'f1'");
}

/** @brief Tests that the loss is read from the training loss of the epoch. */
TEST(Small_WatchedMetric, TheLossIsTheTrainingLossOfTheEpoch)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::optional<double> value,
        Train::watched_value(epoch_metrics(false), watched("loss", MetricSplit::Train)));

    EXPECT_DOUBLE_EQ(value.value_or(-1.0), 2.0);
}

/** @brief Tests that a metric is read from the split the watched metric names. */
TEST(Small_WatchedMetric, AMetricIsReadFromItsSplit)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::optional<double> trained,
        Train::watched_value(epoch_metrics(true), watched("accuracy", MetricSplit::Train)));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::optional<double> validated,
        Train::watched_value(epoch_metrics(true),
                             watched("accuracy", MetricSplit::Validation)));

    EXPECT_DOUBLE_EQ(trained.value_or(-1.0), 0.5);
    EXPECT_DOUBLE_EQ(validated.value_or(-1.0), 0.75);
}

/** @brief Tests that an epoch that ran no validation gives its watcher nothing. */
TEST(Small_WatchedMetric, AnEpochWithoutValidationGivesNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::optional<double> value,
        Train::watched_value(epoch_metrics(false),
                             watched("accuracy", MetricSplit::Validation)));

    EXPECT_FALSE(value.has_value());
}

/** @brief Tests that a name a split did not measure is refused with what the split holds. */
TEST(Small_WatchedMetric, ANameASplitLacksIsRefusedWithWhatItHolds)
{
    SA_EXPECT_FAILURE(
        Train::watched_value(epoch_metrics(true), watched("f1", MetricSplit::Validation)),
        StatusCode::InvalidDescription, "validation", "'f1'", "'accuracy'");
}
