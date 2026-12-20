/**************************************************************************/
/* test_checkpoint_policy.cpp                                             */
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
 * @file test_checkpoint_policy.cpp
 * @brief Tests CheckpointPolicy: which files it writes, which it removes and what it keeps.
 * @author Mustafa Garip
 * @see tests/layers/train/test_checkpoint_policy.md
 */

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/train/checkpoint_policy.hpp>
#include <SushiAI/train/metric_goal.hpp>

using namespace SushiAI;
using Train::CheckpointPolicy;
using Train::CheckpointPolicyOptions;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

namespace
{
    /** @brief Records the file name of every save and of every removal, and fails on request. */
    class RecordingStore final : public Train::CheckpointStore
    {
        public:
            /** @brief Records the file name of @p path, or returns the failure it was set to. */
            Status save(const std::filesystem::path& path) noexcept override
            {
                if (fail_saves)
                    return Status::from_message(StatusCode::InvalidFile, []()
                    {
                        return std::string("the store was told to fail");
                    });

                saved.push_back(path.filename().generic_string());
                return Status();
            }

            /** @brief Records the file name of @p path. */
            Status remove(const std::filesystem::path& path) noexcept override
            {
                removed.push_back(path.filename().generic_string());
                return Status();
            }

            std::vector<std::string> saved;   /**< The file names saved, in order. */
            std::vector<std::string> removed; /**< The file names removed, in order. */
            bool fail_saves = false;          /**< Whether save() fails. */
    };

    /** @brief Returns options that write into the folder "run" and nothing unless asked. */
    CheckpointPolicyOptions quiet_options()
    {
        CheckpointPolicyOptions options;
        options.directory = "run";
        options.save_last = false;
        options.save_best = false;
        options.keep_top_k = 0;
        return options;
    }

    /** @brief Returns the epochs of the files @p policy keeps, best first. */
    std::vector<std::int64_t> kept_epochs(const CheckpointPolicy& policy)
    {
        std::vector<std::int64_t> epochs;
        for (const Train::KeptCheckpoint& kept : policy.kept())
            epochs.push_back(kept.epoch);

        return epochs;
    }

    /** @brief Views the scalars of @p state. */
    SushiRuntime::span<const Optim::StateScalar> scalars_of(const Optim::RunState& state)
    {
        return SushiRuntime::span<const Optim::StateScalar>(state.scalars.data(),
                                                            state.scalars.size());
    }
} // namespace

/** @brief Tests that last.sushi follows every observation when the options ask for it. */
TEST(Small_CheckpointPolicy, TheLastFileFollowsEveryObservation)
{
    RecordingStore store;
    CheckpointPolicyOptions options = quiet_options();
    options.save_last = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> policy,
                            CheckpointPolicy::make(options, store));

    SA_EXPECT_OK(policy->observe(1, 0.9));
    SA_EXPECT_OK(policy->observe(2, 1.4));

    EXPECT_THAT(store.saved, ElementsAre("last.sushi", "last.sushi"));
}

/** @brief Tests that best.sushi is written at a best value and not at a worse one. */
TEST(Small_CheckpointPolicy, TheBestFileFollowsABestValueOnly)
{
    RecordingStore store;
    CheckpointPolicyOptions options = quiet_options();
    options.save_best = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> policy,
                            CheckpointPolicy::make(options, store));

    SA_EXPECT_OK(policy->observe(1, 0.9));
    SA_EXPECT_OK(policy->observe(2, 1.4));
    SA_EXPECT_OK(policy->observe(3, 0.3));

    EXPECT_THAT(store.saved, ElementsAre("best.sushi", "best.sushi"));
    EXPECT_DOUBLE_EQ(policy->best().value_or(0.0), 0.3);
}

/** @brief Tests that the policy keeps the best keep_top_k epoch files and removes the rest. */
TEST(Small_CheckpointPolicy, TheBestEpochFilesAreKeptAndTheOthersRemoved)
{
    RecordingStore store;
    CheckpointPolicyOptions options = quiet_options();
    options.keep_top_k = 2;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> policy,
                            CheckpointPolicy::make(options, store));

    SA_EXPECT_OK(policy->observe(1, 0.9));
    SA_EXPECT_OK(policy->observe(2, 0.5));
    SA_EXPECT_OK(policy->observe(3, 0.7));
    SA_EXPECT_OK(policy->observe(4, 0.8));

    EXPECT_THAT(store.saved, ElementsAre("epoch_1.sushi", "epoch_2.sushi", "epoch_3.sushi"));
    EXPECT_THAT(store.removed, ElementsAre("epoch_1.sushi"));
    EXPECT_THAT(kept_epochs(*policy), ElementsAre(2, 3));
}

/** @brief Tests that the larger values are the ones kept under Maximise. */
TEST(Small_CheckpointPolicy, TheLargerValuesAreKeptUnderMaximise)
{
    RecordingStore store;
    CheckpointPolicyOptions options = quiet_options();
    options.keep_top_k = 1;
    options.goal = Train::MetricGoal::Maximise;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> policy,
                            CheckpointPolicy::make(options, store));

    SA_EXPECT_OK(policy->observe(1, 0.6));
    SA_EXPECT_OK(policy->observe(2, 0.8));

    EXPECT_THAT(store.removed, ElementsAre("epoch_1.sushi"));
    EXPECT_THAT(kept_epochs(*policy), ElementsAre(2));
}

/** @brief Tests that of two equal values the earlier epoch stays ahead. */
TEST(Small_CheckpointPolicy, AnEqualValueStaysBehindTheEarlierEpoch)
{
    RecordingStore store;
    CheckpointPolicyOptions options = quiet_options();
    options.keep_top_k = 2;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> policy,
                            CheckpointPolicy::make(options, store));

    SA_EXPECT_OK(policy->observe(1, 0.5));
    SA_EXPECT_OK(policy->observe(2, 0.5));
    SA_EXPECT_OK(policy->observe(3, 0.5));

    EXPECT_THAT(kept_epochs(*policy), ElementsAre(1, 2));
    EXPECT_THAT(store.removed, IsEmpty());
}

/** @brief Tests that a value that is no number is neither the best nor kept, yet last is saved. */
TEST(Small_CheckpointPolicy, AValueThatIsNotFiniteIsNeitherBestNorKept)
{
    RecordingStore store;
    CheckpointPolicyOptions options = quiet_options();
    options.save_last = true;
    options.save_best = true;
    options.keep_top_k = 1;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> policy,
                            CheckpointPolicy::make(options, store));

    SA_EXPECT_OK(policy->observe(1, std::numeric_limits<double>::quiet_NaN()));

    EXPECT_THAT(store.saved, ElementsAre("last.sushi"));
    EXPECT_FALSE(policy->best().has_value());
    EXPECT_THAT(kept_epochs(*policy), IsEmpty());
}

/** @brief Tests that the failure of the store is the failure of the observation. */
TEST(Small_CheckpointPolicy, AFailureOfTheStoreIsReturned)
{
    RecordingStore store;
    store.fail_saves = true;
    CheckpointPolicyOptions options = quiet_options();
    options.save_last = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> policy,
                            CheckpointPolicy::make(options, store));

    SA_EXPECT_FAILURE(policy->observe(1, 0.5), StatusCode::InvalidFile,
                      "the store was told to fail");
}

/** @brief Tests that the scalars one policy lists give another its best value and its files. */
TEST(Small_CheckpointPolicy, TheKeptScalarsRestoreTheBestAndTheFiles)
{
    RecordingStore store;
    CheckpointPolicyOptions options = quiet_options();
    options.save_best = true;
    options.keep_top_k = 2;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> saved,
                            CheckpointPolicy::make(options, store));
    SA_EXPECT_OK(saved->observe(1, 0.9));
    SA_EXPECT_OK(saved->observe(2, 0.5));
    Optim::RunState state;
    SA_EXPECT_OK(saved->append_run_state(state));
    RecordingStore resumed_store;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> resumed,
                            CheckpointPolicy::make(options, resumed_store));

    SA_EXPECT_OK(resumed->restore_run_scalars(scalars_of(state)));
    SA_EXPECT_OK(resumed->observe(3, 0.7));

    EXPECT_THAT(kept_epochs(*resumed), ElementsAre(2, 3));
    EXPECT_THAT(resumed_store.saved, ElementsAre("epoch_3.sushi"));
    EXPECT_THAT(resumed_store.removed, ElementsAre("epoch_1.sushi"));
    EXPECT_DOUBLE_EQ(resumed->best().value_or(0.0), 0.5);
}

/** @brief Tests that a run state without the scalars is refused with the key that keeps them. */
TEST(Small_CheckpointPolicy, ARunStateWithoutItsScalarsIsRefused)
{
    RecordingStore store;
    CheckpointPolicyOptions options = quiet_options();
    options.save_last = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> policy,
                            CheckpointPolicy::make(options, store));
    const Optim::RunState empty;

    SA_EXPECT_FAILURE(policy->restore_run_scalars(scalars_of(empty)), StatusCode::Incompatible,
                      "checkpoint_policy.best", "'checkpoint_policy'");
}

/** @brief Tests that the path of an epoch file is the folder and the epoch's file name. */
TEST(Small_CheckpointPolicy, TheEpochPathIsUnderTheDirectory)
{
    RecordingStore store;
    CheckpointPolicyOptions options = quiet_options();
    options.keep_top_k = 1;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CheckpointPolicy> policy,
                            CheckpointPolicy::make(options, store));

    EXPECT_EQ(policy->epoch_path(12), std::filesystem::path("run") / "epoch_12.sushi");
}

/** @brief Tests that options that write no file are refused. */
TEST(Small_CheckpointPolicy, OptionsThatWriteNoFileAreRefused)
{
    RecordingStore store;

    SA_EXPECT_FAILURE(CheckpointPolicy::make(quiet_options(), store),
                      StatusCode::InvalidDescription, "'checkpoint_policy'", "'save_last'",
                      "'save_best'", "'keep_top_k'");
}

/** @brief Tests that options without a directory are refused. */
TEST(Small_CheckpointPolicy, AnEmptyDirectoryIsRefused)
{
    RecordingStore store;
    CheckpointPolicyOptions options;
    options.directory.clear();

    SA_EXPECT_FAILURE(CheckpointPolicy::make(options, store), StatusCode::InvalidDescription,
                      "'directory'");
}

/** @brief Tests that a negative count of kept files is refused. */
TEST(Small_CheckpointPolicy, ANegativeCountOfKeptFilesIsRefused)
{
    RecordingStore store;
    CheckpointPolicyOptions options = quiet_options();
    options.keep_top_k = -1;

    SA_EXPECT_FAILURE(CheckpointPolicy::make(options, store), StatusCode::InvalidDescription,
                      "'keep_top_k'", "-1");
}
