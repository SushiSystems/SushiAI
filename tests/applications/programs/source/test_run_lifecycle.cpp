/**************************************************************************/
/* test_run_lifecycle.cpp                                                 */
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
 * @file test_run_lifecycle.cpp
 * @brief Tests the validation, the early stop, the checkpoints and the records of a training run.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_run_lifecycle.md
 */

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/trainer.hpp>

#include "run_lifecycle.hpp"
#include "tiny_run_files.hpp"
#include "training_program.hpp"

using namespace SushiAI;
using ::testing::StartsWith;

// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace TinyRun = SushiAI::Apps::TinyRunTest;

namespace
{
    /** @brief The batches of one epoch of the training data. */
    constexpr std::uint64_t K_BATCHES = 2;

    /** @brief The members of a file that validates one batch of rings behind every epoch. */
    constexpr const char* K_VALIDATION =
        R"(, "validation": {"data": {"type": "rings", "batch_size": 8, "batches": 1,
                                     "classes": 4, "seed": 11}})";

    /** @brief Lists the one metric the objective of the tiny run measures. */
    constexpr std::string_view K_METRIC_NAMES[] = {Train::K_ACCURACY_METRIC};

    /** @brief Lists a metric only a validation pass reports. */
    constexpr std::string_view K_VALIDATION_NAMES[] = {"map50"};

    /**
     * @brief Returns the tiny run's training file at version 7 with @p epochs epochs and
     *        @p members behind them: `rings` in two batches of eight, `adamw`.
     */
    Config::TrainSpec lifecycle_spec(std::int64_t epochs, const std::string& members)
    {
        const std::string text = R"({
            "sushiai_train": 7,
            "model": "tiny_model.json",
            "objective": {"type": "cross_entropy"},
            "data": {"type": "rings", "batch_size": 8, "batches": 2, "classes": 4,
                     "seed": 3735928559},
            "optimizer": {"type": "adamw", "learning_rate": 3e-3},
            "epochs": )" + std::to_string(epochs) + members + "}";
        const Config::Value root = SaTest::require_value(Config::parse_json(text, "<test>"));
        return SaTest::require_value(
            Config::parse_train(root, "<test>", TinyRun::tiny_run_directory()));
    }

    /** @brief Returns the members of a JSONL sink that writes @p path. */
    std::string sink_members(const std::filesystem::path& path)
    {
        return R"(, "metric_sinks": [{"type": "jsonl", "path": ")" + path.generic_string() +
               R"("}])";
    }

    /** @brief Returns the lines of the text file at @p path, none for a file that is absent. */
    std::vector<std::string> lines_of(const std::filesystem::path& path)
    {
        std::vector<std::string> lines;
        std::ifstream file(path);
        for (std::string line; std::getline(file, line);)
            lines.push_back(line);

        return lines;
    }

    /** @brief Returns the names of the files in @p folder. */
    std::vector<std::string> files_in(const std::filesystem::path& folder)
    {
        std::vector<std::string> names;
        for (const std::filesystem::directory_entry& entry :
             std::filesystem::directory_iterator(folder))
            names.push_back(entry.path().filename().generic_string());

        return names;
    }

    /** @brief Gives each case an engine and a folder of its own that is removed behind it. */
    class Medium_RunLifecycle : public SaTest::EngineTest
    {
        protected:
            /** @brief Trains @p spec with the lines of the run kept off the test's output. */
            Result<Apps::TrainingOutcome> train(const Config::TrainSpec& spec)
            {
                testing::internal::CaptureStdout();
                Result<Apps::TrainingOutcome> outcome =
                    Apps::run_training_file("<test>", spec, backend());
                (void)testing::internal::GetCapturedStdout();
                return outcome;
            }

            /** @brief Names the folder of the case that is running. */
            const std::string folder_name_ =
                std::string("sushiai_run_lifecycle_") +
                ::testing::UnitTest::GetInstance()->current_test_info()->name();

            /** @brief The folder the case writes into. */
            SaTest::ScratchDirectory folder_{folder_name_.c_str()};
    };
} // namespace

/** @brief Tests that a file with none of the five keys builds no lifecycle. */
TEST(Small_RunLifecycle, AFileWithNoLifecycleKeyBuildsNone)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::RunLifecycle> lifecycle,
                            Apps::RunLifecycle::make(lifecycle_spec(2, ""), K_METRIC_NAMES, {}));

    EXPECT_EQ(lifecycle, nullptr);
}

/** @brief Tests that the spike guard's limit of spikes in a row ends the run with a remedy. */
TEST(Small_RunLifecycle, TheLimitOfSpikesInARowEndsTheRun)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Apps::RunLifecycle> lifecycle,
        Apps::RunLifecycle::make(
            lifecycle_spec(2, R"(, "spike_guard": {"max_consecutive": 2})"), K_METRIC_NAMES, {}));
    ASSERT_NE(lifecycle, nullptr);
    Train::StepMetrics diverged;
    diverged.loss = std::numeric_limits<double>::quiet_NaN();

    SA_EXPECT_OK(lifecycle->after_step(diverged, 0));

    SA_EXPECT_FAILURE(lifecycle->after_step(diverged, 1), StatusCode::InvalidDescription,
                      "2 steps in a row", "epoch 1 batch 1", "'clip_norm'");
}

/** @brief Tests that a watched metric the objective does not measure refuses the lifecycle. */
TEST(Small_RunLifecycle, AWatchedMetricTheObjectiveDoesNotMeasureIsRefused)
{
    SA_EXPECT_FAILURE(
        Apps::RunLifecycle::make(
            lifecycle_spec(2, R"(, "early_stopping": {"metric": "recall", "mode": "max"})"),
            K_METRIC_NAMES, {}),
        StatusCode::InvalidDescription, "'early_stopping'", "'recall'", "'accuracy'");
}

/** @brief Tests that a watched name is looked up in the split the watcher reads it from. */
TEST(Small_RunLifecycle, AWatchedNameIsLookedUpInTheSplitItIsReadFrom)
{
    const std::string members = std::string(K_VALIDATION) +
        R"(, "early_stopping": {"metric": "map50", "split": "validation", "mode": "max"})";

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::RunLifecycle> lifecycle,
                            Apps::RunLifecycle::make(lifecycle_spec(2, members), K_METRIC_NAMES,
                                                     K_VALIDATION_NAMES));
    EXPECT_NE(lifecycle, nullptr);

    SA_EXPECT_FAILURE(Apps::RunLifecycle::make(lifecycle_spec(2, members), K_METRIC_NAMES,
                                               K_METRIC_NAMES),
                      StatusCode::InvalidDescription, "'early_stopping'", "'map50'");
}

/** @brief Tests that a sink type no row holds refuses the lifecycle and opens no file. */
TEST(Small_RunLifecycle, AnUnknownSinkTypeIsRefused)
{
    SA_EXPECT_FAILURE(
        Apps::RunLifecycle::make(
            lifecycle_spec(2, R"(, "metric_sinks": [{"type": "tensorboard",
                                                     "path": "no_such_folder/run.log"}])"),
            K_METRIC_NAMES, {}),
        StatusCode::InvalidDescription, "'metric_sinks'", "'tensorboard'", "'jsonl'");
    EXPECT_FALSE(std::filesystem::exists(TinyRun::tiny_run_directory() / "no_such_folder"));
}

/** @brief Tests that a validated run writes a train and a validation record for each epoch. */
TEST_F(Medium_RunLifecycle, AValidatedRunWritesTwoRecordsAnEpoch)
{
    const std::filesystem::path metrics = folder_.path() / "metrics.jsonl";

    SA_EXPECT_OK(train(lifecycle_spec(2, K_VALIDATION + sink_members(metrics))));

    const std::vector<std::string> lines = lines_of(metrics);
    ASSERT_EQ(lines.size(), 4u);
    EXPECT_THAT(lines[0], StartsWith(R"({ "split": "train", "epoch": 1, "updates": 2, "loss": )"));
    EXPECT_THAT(lines[1],
                StartsWith(R"({ "split": "validation", "epoch": 1, "updates": 2, "accuracy": )"));
    EXPECT_THAT(lines[2], StartsWith(R"({ "split": "train", "epoch": 2, "updates": 4, "loss": )"));
    EXPECT_THAT(lines[3],
                StartsWith(R"({ "split": "validation", "epoch": 2, "updates": 4, "accuracy": )"));
}

/** @brief Tests that a validation every second epoch leaves the first epoch without a record. */
TEST_F(Medium_RunLifecycle, AValidationEverySecondEpochSkipsTheFirst)
{
    const std::filesystem::path metrics = folder_.path() / "metrics.jsonl";
    const std::string validation =
        R"(, "validation": {"data": {"type": "rings", "batch_size": 8, "batches": 1,
                                     "classes": 4, "seed": 11}, "every_epochs": 2})";

    SA_EXPECT_OK(train(lifecycle_spec(2, validation + sink_members(metrics))));

    const std::vector<std::string> lines = lines_of(metrics);
    ASSERT_EQ(lines.size(), 3u);
    EXPECT_THAT(lines[0], StartsWith(R"({ "split": "train", "epoch": 1,)"));
    EXPECT_THAT(lines[1], StartsWith(R"({ "split": "train", "epoch": 2,)"));
    EXPECT_THAT(lines[2], StartsWith(R"({ "split": "validation", "epoch": 2,)"));
}

/** @brief Tests that an early stopping ends a run of five epochs behind its patience. */
TEST_F(Medium_RunLifecycle, AnEarlyStoppingEndsTheRunBehindItsPatience)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const Apps::TrainingOutcome outcome,
        train(lifecycle_spec(5, R"(, "early_stopping": {"patience": 1, "min_delta": 1000})")));

    EXPECT_EQ(outcome.summary.progress.epoch, 2u);
    EXPECT_EQ(outcome.optimizer_steps, 2 * K_BATCHES);
}

/** @brief Tests that a checkpoint policy writes its two files and a run resumes from the last. */
TEST_F(Medium_RunLifecycle, ARunResumesFromTheLastFileOfItsPolicy)
{
    const std::string policy = R"(, "checkpoint_policy": {"directory": ")" +
                               folder_.path().generic_string() + R"("})";
    SA_EXPECT_OK(train(lifecycle_spec(2, policy)));
    const std::filesystem::path last = folder_.path() / "last.sushi";
    const bool wrote_best = std::filesystem::exists(folder_.path() / "best.sushi");

    SA_ASSERT_OK_AND_ASSIGN(
        const Apps::TrainingOutcome resumed,
        train(lifecycle_spec(2, policy + R"(, "resume": ")" + last.generic_string() + R"(")")));

    EXPECT_TRUE(wrote_best);
    EXPECT_EQ(resumed.summary.progress.epoch, 4u);
    EXPECT_EQ(resumed.optimizer_steps, 4 * K_BATCHES);
}

/** @brief Tests that a policy that keeps one epoch file leaves exactly one behind. */
TEST_F(Medium_RunLifecycle, APolicyThatKeepsOneEpochFileLeavesOne)
{
    const std::string policy =
        R"(, "checkpoint_policy": {"directory": ")" + folder_.path().generic_string() +
        R"(", "save_last": false, "save_best": false, "keep_top_k": 1})";

    SA_EXPECT_OK(train(lifecycle_spec(3, policy)));

    const std::vector<std::string> files = files_in(folder_.path());
    ASSERT_EQ(files.size(), 1u);
    EXPECT_THAT(files.front(), StartsWith("epoch_"));
}

/** @brief Tests that a resumed run goes on behind the records of the run it resumes. */
TEST_F(Medium_RunLifecycle, AResumedRunAppendsItsRecords)
{
    const std::filesystem::path metrics = folder_.path() / "metrics.jsonl";
    const std::string members = R"(, "checkpoint_policy": {"directory": ")" +
                                folder_.path().generic_string() + R"("})" +
                                sink_members(metrics);
    SA_EXPECT_OK(train(lifecycle_spec(2, members)));
    const std::string last = (folder_.path() / "last.sushi").generic_string();

    SA_EXPECT_OK(train(lifecycle_spec(1, members + R"(, "resume": ")" + last + R"(")")));

    const std::vector<std::string> lines = lines_of(metrics);
    ASSERT_EQ(lines.size(), 3u);
    EXPECT_THAT(lines[1], StartsWith(R"({ "split": "train", "epoch": 2, "updates": 4,)"));
    EXPECT_THAT(lines[2], StartsWith(R"({ "split": "train", "epoch": 3, "updates": 6,)"));
}
