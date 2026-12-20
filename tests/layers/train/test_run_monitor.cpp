/**************************************************************************/
/* test_run_monitor.cpp                                                   */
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
 * @file test_run_monitor.cpp
 * @brief Tests RunMonitor: the records it writes and what it gives its two watchers.
 * @author Mustafa Garip
 * @see tests/layers/train/test_run_monitor.md
 */

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/checkpoint_policy.hpp>
#include <SushiAI/train/early_stopping.hpp>
#include <SushiAI/train/metric_sink.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/run_monitor.hpp>
#include <SushiAI/train/watched_metric.hpp>

using namespace SushiAI;
using Train::CheckpointPolicy;
using Train::EarlyStopping;
using Train::EpochMetrics;
using Train::Metric;
using Train::MetricSplit;
using Train::RunMonitor;
using Train::WatchedMetric;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

namespace
{
    /** @brief Holds what the validation split of a validated epoch measured. */
    constexpr std::array<Metric, 1> K_VALIDATED = {Metric{"accuracy", 0.75, true}};

    /** @brief Holds the split and the loss of one record a sink was given. */
    struct SeenRecord
    {
        std::string split;          /**< The split of the record. */
        std::int64_t epoch = 0;     /**< The epoch of the record. */
        std::optional<double> loss; /**< The loss of the record. */
    };

    /** @brief Keeps every record it is given, and fails on request. */
    class RecordingSink final : public Train::MetricSink
    {
        public:
            /** @brief Keeps @p record, or returns the failure it was set to. */
            Status write(const Train::MetricRecord& record) noexcept override
            {
                if (fails)
                    return Status::from_message(StatusCode::InvalidFile, []()
                    {
                        return std::string("the sink was told to fail");
                    });

                seen.push_back(SeenRecord{std::string(record.split), record.epoch, record.loss});
                return Status();
            }

            std::vector<SeenRecord> seen; /**< The records written, in order. */
            bool fails = false;           /**< Whether write() fails. */
    };

    /** @brief Records the file name of each save and how stale a counter was at that time. */
    class RecordingStore final : public Train::CheckpointStore
    {
        public:
            /** @brief Records the file name of @p path and the stale count of the counter. */
            Status save(const std::filesystem::path& path) noexcept override
            {
                saved.push_back(path.filename().generic_string());
                if (stopping != nullptr)
                    stale_at_save.push_back(stopping->stale());

                return Status();
            }

            /** @brief Accepts every removal. */
            Status remove(const std::filesystem::path&) noexcept override
            {
                return Status();
            }

            std::vector<std::string> saved;          /**< The file names saved, in order. */
            std::vector<std::int64_t> stale_at_save; /**< The counter's count at each save. */
            const EarlyStopping* stopping = nullptr; /**< The counter read at a save, or null. */
    };

    /** @brief Returns an epoch numbered @p epoch with the training loss @p loss. */
    EpochMetrics epoch_metrics(std::int64_t epoch, double loss, bool validated = false)
    {
        EpochMetrics metrics;
        metrics.epoch = epoch;
        metrics.updates = epoch * 4;
        metrics.train_loss = loss;
        if (validated)
            metrics.validation =
                SushiRuntime::span<const Metric>(K_VALIDATED.data(), K_VALIDATED.size());

        return metrics;
    }

    /** @brief Returns the accuracy of the validation split as a watched metric. */
    WatchedMetric validation_accuracy()
    {
        WatchedMetric watched;
        watched.name = "accuracy";
        watched.split = MetricSplit::Validation;
        return watched;
    }

    /** @brief Returns a counter that waits @p patience observations of a falling value. */
    std::unique_ptr<EarlyStopping> stopping_of(std::int64_t patience)
    {
        Train::EarlyStoppingOptions options;
        options.patience = patience;
        return Test::require_value(EarlyStopping::make(options));
    }

    /** @brief Returns a policy over @p store that writes last.sushi and best.sushi. */
    std::unique_ptr<CheckpointPolicy> policy_over(Train::CheckpointStore& store,
                                                  Train::MetricGoal goal)
    {
        Train::CheckpointPolicyOptions options;
        options.directory = "run";
        options.goal = goal;
        return Test::require_value(CheckpointPolicy::make(options, store));
    }
} // namespace

/** @brief Tests that the train record of an epoch goes to every sink. */
TEST(Small_RunMonitor, TheTrainRecordGoesToEverySink)
{
    RecordingSink first;
    RecordingSink second;
    RunMonitor monitor;
    SA_EXPECT_OK(monitor.add_sink(first));
    SA_EXPECT_OK(monitor.add_sink(second));

    SA_EXPECT_OK(monitor.observe(epoch_metrics(3, 2.0)));

    ASSERT_EQ(first.seen.size(), 1u);
    ASSERT_EQ(second.seen.size(), 1u);
    EXPECT_EQ(first.seen[0].split, "train");
    EXPECT_EQ(first.seen[0].epoch, 3);
    EXPECT_DOUBLE_EQ(first.seen[0].loss.value_or(-1.0), 2.0);
    EXPECT_EQ(second.seen[0].split, "train");
}

/** @brief Tests that a validated epoch writes a second record, which carries no loss. */
TEST(Small_RunMonitor, AValidatedEpochWritesAValidationRecordWithoutALoss)
{
    RecordingSink sink;
    RunMonitor monitor;
    SA_EXPECT_OK(monitor.add_sink(sink));

    SA_EXPECT_OK(monitor.observe(epoch_metrics(3, 2.0, true)));

    ASSERT_EQ(sink.seen.size(), 2u);
    EXPECT_EQ(sink.seen[0].split, "train");
    EXPECT_EQ(sink.seen[1].split, "validation");
    EXPECT_FALSE(sink.seen[1].loss.has_value());
}

/** @brief Tests that a monitor with no early stopping never ends the run. */
TEST(Small_RunMonitor, AMonitorWithoutAStoppingNeverStops)
{
    RunMonitor monitor;

    SA_EXPECT_OK(monitor.observe(epoch_metrics(1, 2.0)));

    EXPECT_FALSE(monitor.should_stop());
}

/** @brief Tests that the early stopping is given the watched value of each epoch. */
TEST(Small_RunMonitor, TheStoppingIsGivenTheWatchedValue)
{
    const std::unique_ptr<EarlyStopping> stopping = stopping_of(1);
    RunMonitor monitor;
    SA_EXPECT_OK(monitor.watch_for_stopping(*stopping, WatchedMetric()));

    SA_EXPECT_OK(monitor.observe(epoch_metrics(1, 2.0)));
    const bool stops_after_one = monitor.should_stop();
    SA_EXPECT_OK(monitor.observe(epoch_metrics(2, 3.0)));

    EXPECT_FALSE(stops_after_one);
    EXPECT_TRUE(monitor.should_stop());
    EXPECT_DOUBLE_EQ(stopping->best().value_or(-1.0), 2.0);
}

/** @brief Tests that an epoch that ran no validation gives a validation watcher no observation. */
TEST(Small_RunMonitor, AnEpochWithoutValidationGivesTheStoppingNoObservation)
{
    const std::unique_ptr<EarlyStopping> stopping = stopping_of(1);
    RunMonitor monitor;
    SA_EXPECT_OK(monitor.watch_for_stopping(*stopping, validation_accuracy()));

    SA_EXPECT_OK(monitor.observe(epoch_metrics(1, 2.0)));
    SA_EXPECT_OK(monitor.observe(epoch_metrics(2, 2.0)));

    EXPECT_EQ(stopping->stale(), 0);
    EXPECT_FALSE(monitor.should_stop());
}

/** @brief Tests that the checkpoint policy is given the watched value of the epoch. */
TEST(Small_RunMonitor, ThePolicyIsGivenTheWatchedValue)
{
    RecordingStore store;
    const std::unique_ptr<CheckpointPolicy> policy =
        policy_over(store, Train::MetricGoal::Maximise);
    RunMonitor monitor;
    SA_EXPECT_OK(monitor.watch_for_checkpoints(*policy, validation_accuracy()));

    SA_EXPECT_OK(monitor.observe(epoch_metrics(1, 2.0, true)));

    EXPECT_THAT(store.saved, ElementsAre("best.sushi", "last.sushi"));
    EXPECT_DOUBLE_EQ(policy->best().value_or(-1.0), 0.75);
}

/** @brief Tests that an epoch that ran no validation still writes the last file, and no best. */
TEST(Small_RunMonitor, AnEpochWithoutValidationStillWritesTheLastFile)
{
    RecordingStore store;
    const std::unique_ptr<CheckpointPolicy> policy =
        policy_over(store, Train::MetricGoal::Maximise);
    RunMonitor monitor;
    SA_EXPECT_OK(monitor.watch_for_checkpoints(*policy, validation_accuracy()));

    SA_EXPECT_OK(monitor.observe(epoch_metrics(1, 2.0)));

    EXPECT_THAT(store.saved, ElementsAre("last.sushi"));
    EXPECT_FALSE(policy->best().has_value());
}

/** @brief Tests that a file the policy writes is written after the counter took the epoch. */
TEST(Small_RunMonitor, TheStoppingTakesTheEpochBeforeThePolicyWrites)
{
    const std::unique_ptr<EarlyStopping> stopping = stopping_of(5);
    RecordingStore store;
    store.stopping = stopping.get();
    const std::unique_ptr<CheckpointPolicy> policy =
        policy_over(store, Train::MetricGoal::Minimise);
    RunMonitor monitor;
    SA_EXPECT_OK(monitor.watch_for_stopping(*stopping, WatchedMetric()));
    SA_EXPECT_OK(monitor.watch_for_checkpoints(*policy, WatchedMetric()));

    SA_EXPECT_OK(monitor.observe(epoch_metrics(1, 2.0)));
    SA_EXPECT_OK(monitor.observe(epoch_metrics(2, 3.0)));

    EXPECT_THAT(store.saved, ElementsAre("best.sushi", "last.sushi", "last.sushi"));
    EXPECT_THAT(store.stale_at_save, ElementsAre(0, 0, 1));
}

/** @brief Tests that the failure of a sink is returned and reaches neither watcher. */
TEST(Small_RunMonitor, AFailureOfASinkIsReturnedBeforeTheWatchers)
{
    RecordingSink sink;
    sink.fails = true;
    RecordingStore store;
    const std::unique_ptr<CheckpointPolicy> policy =
        policy_over(store, Train::MetricGoal::Minimise);
    RunMonitor monitor;
    SA_EXPECT_OK(monitor.add_sink(sink));
    SA_EXPECT_OK(monitor.watch_for_checkpoints(*policy, WatchedMetric()));

    SA_EXPECT_FAILURE(monitor.observe(epoch_metrics(1, 2.0)), StatusCode::InvalidFile,
                      "the sink was told to fail");
    EXPECT_THAT(store.saved, IsEmpty());
}
