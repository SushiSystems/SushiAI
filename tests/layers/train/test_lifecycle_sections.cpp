/**************************************************************************/
/* test_lifecycle_sections.cpp                                            */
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
 * @file test_lifecycle_sections.cpp
 * @brief Tests the readers of the four lifecycle keys of a training file.
 * @author Mustafa Garip
 * @see tests/layers/train/test_lifecycle_sections.md
 */

#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/lifecycle_sections.hpp>
#include <SushiAI/train/metric_goal.hpp>
#include <SushiAI/train/watched_metric.hpp>

using namespace SushiAI;
using Train::MetricGoal;
using Train::MetricSplit;

namespace
{
    /** @brief Returns the tree of the JSON @p text. */
    Config::Value parsed(std::string_view text)
    {
        return Test::require_value(Config::parse_json(text, "<test>"));
    }

    /** @brief Holds the folder a relative path of a section resolves against. */
    const std::filesystem::path K_BASE = "runs";
} // namespace

/** @brief Tests that a null value reads as no section, for each of the four readers. */
TEST(Small_LifecycleSections, ANullValueReadsAsNoSection)
{
    const Config::Value absent;

    SA_ASSERT_OK_AND_ASSIGN(const auto stopping,
                            Train::read_early_stopping_section(absent, false));
    SA_ASSERT_OK_AND_ASSIGN(const auto policy,
                            Train::read_checkpoint_policy_section(absent, K_BASE, false));
    SA_ASSERT_OK_AND_ASSIGN(const auto guard, Train::read_spike_guard_section(absent));
    SA_ASSERT_OK_AND_ASSIGN(const auto sinks, Train::read_metric_sinks_section(absent, K_BASE));

    EXPECT_FALSE(stopping.has_value());
    EXPECT_FALSE(policy.has_value());
    EXPECT_FALSE(guard.has_value());
    EXPECT_TRUE(sinks.empty());
}

/** @brief Tests that an empty early stopping watches the training loss with the defaults. */
TEST(Small_LifecycleSections, AnEmptyEarlyStoppingWatchesTheTrainingLoss)
{
    SA_ASSERT_OK_AND_ASSIGN(const auto section,
                            Train::read_early_stopping_section(parsed("{}"), false));

    ASSERT_TRUE(section.has_value());
    EXPECT_EQ(section->watched.name, "loss");
    EXPECT_EQ(section->watched.split, MetricSplit::Train);
    EXPECT_EQ(section->options.goal, MetricGoal::Minimise);
    EXPECT_EQ(section->options.patience, 10);
    EXPECT_DOUBLE_EQ(section->options.min_delta, 0.0);
}

/** @brief Tests that the validation split is the default of a file that has one. */
TEST(Small_LifecycleSections, TheValidationSplitIsTheDefaultOfAFileThatHasOne)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const auto section,
        Train::read_early_stopping_section(
            parsed(R"({"metric": "accuracy", "mode": "max"})"), true));

    ASSERT_TRUE(section.has_value());
    EXPECT_EQ(section->watched.split, MetricSplit::Validation);
}

/** @brief Tests that every key of an early stopping is read. */
TEST(Small_LifecycleSections, EveryKeyOfAnEarlyStoppingIsRead)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const auto section,
        Train::read_early_stopping_section(
            parsed(R"({"metric": "accuracy", "split": "train", "mode": "max",
                       "patience": 3, "min_delta": 0.01})"),
            true));

    ASSERT_TRUE(section.has_value());
    EXPECT_EQ(section->watched.name, "accuracy");
    EXPECT_EQ(section->watched.split, MetricSplit::Train);
    EXPECT_EQ(section->options.goal, MetricGoal::Maximise);
    EXPECT_EQ(section->options.patience, 3);
    EXPECT_DOUBLE_EQ(section->options.min_delta, 0.01);
}

/** @brief Tests that a metric other than the loss needs its direction stated. */
TEST(Small_LifecycleSections, AMetricOtherThanTheLossNeedsAMode)
{
    SA_EXPECT_FAILURE(
        Train::read_early_stopping_section(parsed(R"({"metric": "accuracy"})"), false),
        StatusCode::InvalidDescription, "early_stopping", "'accuracy'", "'mode'");
}

/** @brief Tests that a split that is neither of the two is refused. */
TEST(Small_LifecycleSections, ASplitThatIsNoSplitIsRefused)
{
    SA_EXPECT_FAILURE(
        Train::read_early_stopping_section(parsed(R"({"split": "test"})"), false),
        StatusCode::InvalidDescription, "'test'", "'train'", "'validation'");
}

/** @brief Tests that a mode that is neither min nor max is refused with the key. */
TEST(Small_LifecycleSections, AModeThatIsNoDirectionIsRefused)
{
    SA_EXPECT_FAILURE(
        Train::read_early_stopping_section(parsed(R"({"mode": "lower"})"), false),
        StatusCode::InvalidDescription, "mode", "'lower'", "'min'", "'max'");
}

/** @brief Tests that a key the early stopping does not know is refused. */
TEST(Small_LifecycleSections, AnUnknownKeyOfAnEarlyStoppingIsRefused)
{
    SA_EXPECT_FAILURE(
        Train::read_early_stopping_section(parsed(R"({"patiense": 3})"), false),
        StatusCode::InvalidDescription, "early_stopping", "patiense");
}

/** @brief Tests that an early stopping that is no object is refused. */
TEST(Small_LifecycleSections, AnEarlyStoppingThatIsNoObjectIsRefused)
{
    SA_EXPECT_FAILURE(Train::read_early_stopping_section(parsed("5"), false),
                      StatusCode::InvalidDescription, "early_stopping");
}

/** @brief Tests that a checkpoint policy resolves its directory against the base folder. */
TEST(Small_LifecycleSections, ACheckpointPolicyResolvesItsDirectory)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const auto section,
        Train::read_checkpoint_policy_section(parsed(R"({"directory": "checkpoints"})"),
                                              K_BASE, false));

    ASSERT_TRUE(section.has_value());
    EXPECT_EQ(section->options.directory, K_BASE / "checkpoints");
    EXPECT_EQ(section->watched.name, "loss");
    EXPECT_TRUE(section->options.save_last);
    EXPECT_TRUE(section->options.save_best);
    EXPECT_EQ(section->options.keep_top_k, 0);
}

/** @brief Tests that every key of a checkpoint policy is read. */
TEST(Small_LifecycleSections, EveryKeyOfACheckpointPolicyIsRead)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const auto section,
        Train::read_checkpoint_policy_section(
            parsed(R"({"directory": "checkpoints", "metric": "f1", "split": "validation",
                       "mode": "max", "save_last": false, "save_best": false,
                       "keep_top_k": 3})"),
            K_BASE, true));

    ASSERT_TRUE(section.has_value());
    EXPECT_EQ(section->watched.name, "f1");
    EXPECT_EQ(section->watched.split, MetricSplit::Validation);
    EXPECT_EQ(section->options.goal, MetricGoal::Maximise);
    EXPECT_FALSE(section->options.save_last);
    EXPECT_FALSE(section->options.save_best);
    EXPECT_EQ(section->options.keep_top_k, 3);
}

/** @brief Tests that a checkpoint policy without a directory is refused. */
TEST(Small_LifecycleSections, ACheckpointPolicyWithoutADirectoryIsRefused)
{
    SA_EXPECT_FAILURE(Train::read_checkpoint_policy_section(parsed("{}"), K_BASE, false),
                      StatusCode::InvalidDescription, "checkpoint_policy", "directory");
}

/** @brief Tests that a save_last that is no boolean is refused. */
TEST(Small_LifecycleSections, ASaveLastThatIsNoBooleanIsRefused)
{
    SA_EXPECT_FAILURE(
        Train::read_checkpoint_policy_section(
            parsed(R"({"directory": "checkpoints", "save_last": 1})"), K_BASE, false),
        StatusCode::InvalidDescription, "save_last");
}

/** @brief Tests that an empty spike guard holds the defaults. */
TEST(Small_LifecycleSections, AnEmptySpikeGuardHoldsTheDefaults)
{
    SA_ASSERT_OK_AND_ASSIGN(const auto options, Train::read_spike_guard_section(parsed("{}")));

    ASSERT_TRUE(options.has_value());
    EXPECT_DOUBLE_EQ(options->sigma_threshold, 8.0);
    EXPECT_DOUBLE_EQ(options->decay, 0.99);
    EXPECT_EQ(options->warmup_steps, 100);
    EXPECT_EQ(options->max_consecutive, 5);
}

/** @brief Tests that every key of a spike guard is read. */
TEST(Small_LifecycleSections, EveryKeyOfASpikeGuardIsRead)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const auto options,
        Train::read_spike_guard_section(
            parsed(R"({"sigma_threshold": 4.5, "decay": 0.9, "warmup_steps": 20,
                       "max_consecutive": 2})")));

    ASSERT_TRUE(options.has_value());
    EXPECT_DOUBLE_EQ(options->sigma_threshold, 4.5);
    EXPECT_DOUBLE_EQ(options->decay, 0.9);
    EXPECT_EQ(options->warmup_steps, 20);
    EXPECT_EQ(options->max_consecutive, 2);
}

/** @brief Tests that a key the spike guard does not know is refused. */
TEST(Small_LifecycleSections, AnUnknownKeyOfASpikeGuardIsRefused)
{
    SA_EXPECT_FAILURE(Train::read_spike_guard_section(parsed(R"({"action": "skip"})")),
                      StatusCode::InvalidDescription, "spike_guard", "action");
}

/** @brief Tests that the entries of metric_sinks are read in order with resolved paths. */
TEST(Small_LifecycleSections, TheMetricSinksAreReadInOrder)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::vector<Train::MetricSinkSection> sinks,
        Train::read_metric_sinks_section(
            parsed(R"([{"type": "jsonl", "path": "metrics.jsonl"},
                       {"type": "csv", "path": "tables/metrics.csv"}])"),
            K_BASE));

    ASSERT_EQ(sinks.size(), 2u);
    EXPECT_EQ(sinks[0].type, "jsonl");
    EXPECT_EQ(sinks[0].path, K_BASE / "metrics.jsonl");
    EXPECT_EQ(sinks[1].type, "csv");
    EXPECT_EQ(sinks[1].path, K_BASE / "tables" / "metrics.csv");
}

/** @brief Tests that metric_sinks that is no array is refused. */
TEST(Small_LifecycleSections, MetricSinksThatIsNoArrayIsRefused)
{
    SA_EXPECT_FAILURE(
        Train::read_metric_sinks_section(parsed(R"({"type": "jsonl"})"), K_BASE),
        StatusCode::InvalidDescription, "metric_sinks");
}

/** @brief Tests that an entry without a path is refused with its index. */
TEST(Small_LifecycleSections, ASinkEntryWithoutAPathIsRefused)
{
    SA_EXPECT_FAILURE(
        Train::read_metric_sinks_section(parsed(R"([{"type": "jsonl"}])"), K_BASE),
        StatusCode::InvalidDescription, "metric_sinks", "0", "path");
}

/** @brief Tests that two entries that write one file are refused. */
TEST(Small_LifecycleSections, TwoSinkEntriesThatWriteOneFileAreRefused)
{
    SA_EXPECT_FAILURE(
        Train::read_metric_sinks_section(
            parsed(R"([{"type": "jsonl", "path": "metrics.txt"},
                       {"type": "csv", "path": "metrics.txt"}])"),
            K_BASE),
        StatusCode::InvalidDescription, "metric_sinks", "1", "metrics.txt", "earlier entry");
}
