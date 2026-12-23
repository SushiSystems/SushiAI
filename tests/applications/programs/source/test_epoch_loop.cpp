/**************************************************************************/
/* test_epoch_loop.cpp                                                    */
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
 * @file test_epoch_loop.cpp
 * @brief Tests run_epoch_loop, the loop the trainer run and the cluster run share.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include "epoch_loop.hpp"
#include "stop_from_ask.hpp"
#include "training_run.hpp"

using namespace SushiAI;
using SushiAI::Apps::StopTest::StopFromAsk;

namespace
{
    /** @brief Holds the batches of one epoch. */
    constexpr std::size_t K_BATCHES = 3;

    /** @brief Returns the plan of @p epochs epochs that starts at @p epoch and @p batch. */
    Apps::EpochPlan plan_of(std::int64_t epochs, std::int64_t epoch = 0, std::size_t batch = 0)
    {
        Apps::EpochPlan plan;
        plan.epochs = epochs;
        plan.first_epoch = epoch;
        plan.first_batch = batch;
        plan.batches = K_BATCHES;
        return plan;
    }

    /** @brief Returns the plan of one epoch of five batches that reads two for an update. */
    Apps::EpochPlan accumulating_plan(std::size_t first_batch = 0)
    {
        Apps::EpochPlan plan;
        plan.epochs = 1;
        plan.first_batch = first_batch;
        plan.batches = 5;
        plan.accumulation = 2;
        return plan;
    }

    /** @brief Returns steps that note a rate, a batch and an update in @p calls as r, b and U. */
    Apps::EpochSteps recording_steps(std::vector<char>& calls)
    {
        Apps::EpochSteps steps;
        steps.set_rate = [&calls]()
        {
            calls.push_back('r');
        };
        steps.run_step = [&calls](std::size_t)
        {
            calls.push_back('b');
            return Status();
        };
        steps.apply_update = [&calls]()
        {
            calls.push_back('U');
            return Status();
        };
        steps.report = [](std::int64_t, std::int64_t)
        {
        };
        return steps;
    }

    /** @brief Returns steps that note a batch, a progress line and an epoch end as b, p and e. */
    Apps::EpochSteps ending_steps(std::vector<char>& calls)
    {
        Apps::EpochSteps steps;
        steps.run_step = [&calls](std::size_t)
        {
            calls.push_back('b');
            return Status();
        };
        steps.report = [&calls](std::int64_t, std::int64_t)
        {
            calls.push_back('p');
        };
        steps.after_epoch = [&calls](const Apps::UpdateAt&) -> Result<bool>
        {
            calls.push_back('e');
            return true;
        };
        return steps;
    }
} // namespace

/** @brief Tests the epochs a progress line is printed for. */
TEST(Small_EpochLoop, ReportsTheFirstEveryFifthAndTheLastEpoch)
{
    EXPECT_TRUE(Apps::is_reported_epoch(1, 12));
    EXPECT_FALSE(Apps::is_reported_epoch(2, 12));
    EXPECT_TRUE(Apps::is_reported_epoch(5, 12));
    EXPECT_TRUE(Apps::is_reported_epoch(10, 12));
    EXPECT_FALSE(Apps::is_reported_epoch(11, 12));
    EXPECT_TRUE(Apps::is_reported_epoch(12, 12));
}

/** @brief Tests that a resumed run starts at its batch and epoch, then reads every batch. */
TEST(Small_EpochLoop, StartsAtTheSavedBatchAndEntersEachEpoch)
{
    std::vector<std::int64_t> entered;
    std::vector<std::size_t> stepped;
    std::vector<std::int64_t> reported;
    Apps::EpochSteps steps;
    steps.enter_epoch = [&entered](std::int64_t epoch_index)
    {
        entered.push_back(epoch_index);
    };
    steps.run_step = [&stepped](std::size_t index)
    {
        stepped.push_back(index);
        return Status();
    };
    steps.report = [&reported](std::int64_t epoch, std::int64_t)
    {
        reported.push_back(epoch);
    };

    SA_EXPECT_OK(Apps::run_epoch_loop(plan_of(2, 4, 2), steps));

    EXPECT_EQ(entered, (std::vector<std::int64_t>{4, 5}));
    EXPECT_EQ(stepped, (std::vector<std::size_t>{2, 0, 1, 2}));
    EXPECT_EQ(reported, (std::vector<std::int64_t>{1, 2}));
}

/** @brief Tests that the rate is set before every update, and only when a setter is given. */
TEST(Small_EpochLoop, SetsTheRateBeforeEveryUpdate)
{
    std::vector<char> calls;
    Apps::EpochSteps steps;
    steps.set_rate = [&calls]()
    {
        calls.push_back('r');
    };
    steps.run_step = [&calls](std::size_t)
    {
        calls.push_back('u');
        return Status();
    };
    steps.report = [](std::int64_t, std::int64_t)
    {
    };

    SA_EXPECT_OK(Apps::run_epoch_loop(plan_of(1), steps));

    EXPECT_EQ(calls, (std::vector<char>{'r', 'u', 'r', 'u', 'r', 'u'}));
}

/** @brief Tests that the hook after an update sees each update of the run in the run's terms. */
TEST(Small_EpochLoop, CallsTheHookAfterEveryUpdateWithItsPlaceInTheRun)
{
    std::vector<Apps::UpdateAt> seen;
    Apps::EpochSteps steps;
    steps.run_step = [](std::size_t)
    {
        return Status();
    };
    steps.report = [](std::int64_t, std::int64_t)
    {
    };
    steps.after_update = [&seen](const Apps::UpdateAt& at)
    {
        seen.push_back(at);
        return Status();
    };

    SA_EXPECT_OK(Apps::run_epoch_loop(plan_of(2, 4, 2), steps));

    ASSERT_EQ(seen.size(), 4u);
    EXPECT_EQ(seen[0].epoch, 1);
    EXPECT_EQ(seen[0].batch, 2u);
    EXPECT_EQ(seen[0].updates, 1);
    EXPECT_EQ(seen[1].epoch, 2);
    EXPECT_EQ(seen[1].batch, 0u);
    EXPECT_EQ(seen[1].updates, 2);
    EXPECT_EQ(seen[3].epoch, 2);
    EXPECT_EQ(seen[3].batch, 2u);
    EXPECT_EQ(seen[3].updates, 4);
}

/** @brief Tests that a failed hook ends the loop with its status. */
TEST(Small_EpochLoop, AFailedHookEndsTheLoopWithItsStatus)
{
    std::size_t updates = 0;
    Apps::EpochSteps steps;
    steps.run_step = [&updates](std::size_t)
    {
        ++updates;
        return Status();
    };
    steps.report = [](std::int64_t, std::int64_t)
    {
    };
    steps.after_update = [](const Apps::UpdateAt& at) -> Status
    {
        SA_FAIL_IF(at.updates == 2, StatusCode::InvalidFile, "the write after update {} failed",
                   at.updates);
        return Status();
    };

    SA_EXPECT_FAILURE(Apps::run_epoch_loop(plan_of(2), steps), StatusCode::InvalidFile,
                      "after update 2");
    EXPECT_EQ(updates, 2u);
}

/** @brief Tests that the first failed update ends the loop with its status. */
TEST(Small_EpochLoop, StopsAtTheFirstFailedUpdate)
{
    std::size_t updates = 0;
    Apps::EpochSteps steps;
    steps.run_step = [&updates](std::size_t index) -> Status
    {
        ++updates;
        SA_FAIL_IF(index == 1, StatusCode::DeviceFailed, "update {} failed", index);
        return Status();
    };
    steps.report = [](std::int64_t, std::int64_t)
    {
    };

    SA_EXPECT_FAILURE(Apps::run_epoch_loop(plan_of(2), steps), StatusCode::DeviceFailed,
                      "update 1");
    EXPECT_EQ(updates, 2u);
}

/** @brief Tests that an update closes two batches, and the one batch an epoch leaves over. */
TEST(Small_EpochLoop, AnAccumulationUpdatesAfterItsBatchesAndAtTheEndOfAnEpoch)
{
    std::vector<char> calls;
    const Apps::EpochSteps steps = recording_steps(calls);

    SA_EXPECT_OK(Apps::run_epoch_loop(accumulating_plan(), steps));

    EXPECT_EQ(calls, (std::vector<char>{'r', 'b', 'b', 'U', 'r', 'b', 'b', 'U', 'r', 'b', 'U'}));
}

/** @brief Tests that a resumed epoch counts the batches of an update from its first batch. */
TEST(Small_EpochLoop, AResumedEpochCountsAnUpdateFromItsFirstBatch)
{
    std::vector<char> calls;
    const Apps::EpochSteps steps = recording_steps(calls);

    SA_EXPECT_OK(Apps::run_epoch_loop(accumulating_plan(2), steps));

    EXPECT_EQ(calls, (std::vector<char>{'r', 'b', 'b', 'U', 'r', 'b', 'U'}));
}

/** @brief Tests that the hook after an accumulated update names the last batch it read. */
TEST(Small_EpochLoop, AnAccumulatedUpdateIsNamedByItsLastBatch)
{
    std::vector<char> calls;
    std::vector<std::size_t> batches;
    Apps::EpochSteps steps = recording_steps(calls);
    steps.after_update = [&batches](const Apps::UpdateAt& at)
    {
        batches.push_back(at.batch);
        return Status();
    };

    SA_EXPECT_OK(Apps::run_epoch_loop(accumulating_plan(), steps));

    EXPECT_EQ(batches, (std::vector<std::size_t>{1, 3, 4}));
}

/** @brief Tests that an accumulation is refused by steps that cannot apply an update apart. */
TEST(Small_EpochLoop, AnAccumulationWithoutAnUpdateOfItsOwnIsRefused)
{
    std::vector<char> calls;
    Apps::EpochSteps steps = recording_steps(calls);
    steps.apply_update = nullptr;

    SA_EXPECT_FAILURE(Apps::run_epoch_loop(accumulating_plan(), steps),
                      StatusCode::InvalidDescription, "'grad_accum_steps'", "2 batches");
    EXPECT_TRUE(calls.empty());
}

/** @brief Tests that a loop nothing ends early returns the epochs of its plan. */
TEST(Small_EpochLoop, ALoopThatRunsOutReturnsTheEpochsOfItsPlan)
{
    std::vector<char> calls;

    SA_ASSERT_OK_AND_ASSIGN(const Apps::LoopEnd end,
                            Apps::run_epoch_loop(plan_of(3), recording_steps(calls)));

    EXPECT_EQ(end.epochs, 3);
    EXPECT_EQ(end.next_batch, 0u);
    EXPECT_FALSE(end.interrupted);
}

/** @brief Tests that the end of an epoch is given the last update of that epoch. */
TEST(Small_EpochLoop, TheEndOfAnEpochIsGivenItsLastUpdate)
{
    std::vector<char> calls;
    std::vector<Apps::UpdateAt> ended;
    Apps::EpochSteps steps = recording_steps(calls);
    steps.after_epoch = [&ended](const Apps::UpdateAt& at) -> Result<bool>
    {
        ended.push_back(at);
        return true;
    };

    SA_EXPECT_OK(Apps::run_epoch_loop(plan_of(2), steps));

    ASSERT_EQ(ended.size(), 2u);
    EXPECT_EQ(ended[0].epoch, 1);
    EXPECT_EQ(ended[0].batch, K_BATCHES - 1);
    EXPECT_EQ(ended[0].updates, 3);
    EXPECT_EQ(ended[1].epoch, 2);
    EXPECT_EQ(ended[1].updates, 6);
}

/** @brief Tests that the end of an epoch follows its progress line. */
TEST(Small_EpochLoop, TheEndOfAnEpochFollowsItsProgressLine)
{
    std::vector<char> calls;
    Apps::EpochSteps steps;
    steps.run_step = [](std::size_t)
    {
        return Status();
    };
    steps.report = [&calls](std::int64_t, std::int64_t)
    {
        calls.push_back('p');
    };
    steps.after_epoch = [&calls](const Apps::UpdateAt&) -> Result<bool>
    {
        calls.push_back('e');
        return true;
    };

    SA_EXPECT_OK(Apps::run_epoch_loop(plan_of(1), steps));

    EXPECT_EQ(calls, (std::vector<char>{'p', 'e'}));
}

/** @brief Tests that an epoch end that says stop ends the loop, which returns the epochs run. */
TEST(Small_EpochLoop, AnEpochEndThatSaysStopEndsTheLoop)
{
    std::vector<char> calls;
    Apps::EpochSteps steps = recording_steps(calls);
    steps.set_rate = nullptr;
    steps.apply_update = nullptr;
    steps.after_epoch = [](const Apps::UpdateAt& at) -> Result<bool>
    {
        return at.epoch < 2;
    };

    SA_ASSERT_OK_AND_ASSIGN(const Apps::LoopEnd end, Apps::run_epoch_loop(plan_of(5), steps));

    EXPECT_EQ(end.epochs, 2);
    EXPECT_FALSE(end.interrupted);
    EXPECT_TRUE(end.ended);
    EXPECT_EQ(calls.size(), 2 * K_BATCHES);
}

/** @brief Tests that a slice runs its own epochs and counts the updates made before it. */
TEST(Small_EpochLoop, ASliceRunsItsEpochsAndGoesOnFromTheUpdatesBeforeIt)
{
    std::vector<char> calls;
    Apps::EpochSteps steps = recording_steps(calls);
    steps.set_rate = nullptr;
    steps.apply_update = nullptr;
    std::vector<std::int64_t> entered;
    steps.enter_epoch = [&entered](std::int64_t index)
    {
        entered.push_back(index);
    };
    Apps::EpochPlan plan = plan_of(5, 10);
    plan.from_epoch = 3;
    plan.to_epoch = 4;
    plan.updates_before = 6;

    SA_ASSERT_OK_AND_ASSIGN(const Apps::LoopEnd end, Apps::run_epoch_loop(plan, steps));

    EXPECT_EQ(entered, (std::vector<std::int64_t>{12, 13}));
    EXPECT_EQ(end.epochs, 4);
    EXPECT_EQ(end.updates, 6 + 2 * static_cast<std::int64_t>(K_BATCHES));
    EXPECT_FALSE(end.ended);
}

/** @brief Tests that the failure of an epoch end ends the loop with its status. */
TEST(Small_EpochLoop, AFailedEpochEndEndsTheLoopWithItsStatus)
{
    std::vector<char> calls;
    Apps::EpochSteps steps = recording_steps(calls);
    steps.after_epoch = [](const Apps::UpdateAt&) -> Result<bool>
    {
        return Status::from_message(StatusCode::InvalidFile, []()
        {
            return std::string("the epoch end was told to fail");
        });
    };

    SA_EXPECT_FAILURE(Apps::run_epoch_loop(plan_of(3), steps), StatusCode::InvalidFile,
                      "the epoch end was told to fail");
}

/** @brief Tests that a stop request inside an epoch ends the loop behind that update. */
TEST(Small_EpochLoop, AStopRequestInsideAnEpochEndsTheLoopBehindThatUpdate)
{
    std::vector<char> calls;
    const StopFromAsk stop(5);

    SA_ASSERT_OK_AND_ASSIGN(const Apps::LoopEnd end,
                            Apps::run_epoch_loop(plan_of(4), ending_steps(calls), &stop));

    EXPECT_EQ(end.epochs, 1);
    EXPECT_EQ(end.next_batch, 2u);
    EXPECT_TRUE(end.interrupted);
    EXPECT_EQ(calls, (std::vector<char>{'b', 'b', 'b', 'p', 'e', 'b', 'b'}));
}

/** @brief Tests that a stop request at the last batch of an epoch waits for the epoch's end. */
TEST(Small_EpochLoop, AStopRequestAtTheLastBatchEndsTheLoopBehindTheEpochEnd)
{
    std::vector<char> calls;
    const StopFromAsk stop(3);

    SA_ASSERT_OK_AND_ASSIGN(const Apps::LoopEnd end,
                            Apps::run_epoch_loop(plan_of(4), ending_steps(calls), &stop));

    EXPECT_EQ(end.epochs, 1);
    EXPECT_EQ(end.next_batch, 0u);
    EXPECT_TRUE(end.interrupted);
    EXPECT_EQ(calls, (std::vector<char>{'b', 'b', 'b', 'p', 'e'}));
}

/** @brief Tests that a stop request in the last update of the plan interrupts nothing. */
TEST(Small_EpochLoop, AStopRequestInTheLastUpdateOfThePlanInterruptsNothing)
{
    std::vector<char> calls;
    const StopFromAsk stop(3);

    SA_ASSERT_OK_AND_ASSIGN(const Apps::LoopEnd end,
                            Apps::run_epoch_loop(plan_of(1), ending_steps(calls), &stop));

    EXPECT_EQ(end.epochs, 1);
    EXPECT_EQ(end.next_batch, 0u);
    EXPECT_FALSE(end.interrupted);
}

/** @brief Tests that a stop request is asked once behind each update. */
TEST(Small_EpochLoop, AStopRequestIsAskedOnceBehindEachUpdate)
{
    std::vector<char> calls;
    const StopFromAsk never(1000);

    SA_EXPECT_OK(Apps::run_epoch_loop(plan_of(2), ending_steps(calls), &never));

    EXPECT_EQ(never.asked(), static_cast<int>(2 * K_BATCHES));
}

/** @brief Tests that a stop request waits for the update of the batches it arrived in. */
TEST(Small_EpochLoop, AStopRequestWaitsForTheUpdateOfItsBatches)
{
    std::vector<char> calls;
    const StopFromAsk stop(1);

    SA_ASSERT_OK_AND_ASSIGN(
        const Apps::LoopEnd end,
        Apps::run_epoch_loop(accumulating_plan(), recording_steps(calls), &stop));

    EXPECT_EQ(end.epochs, 0);
    EXPECT_EQ(end.next_batch, 2u);
    EXPECT_TRUE(end.interrupted);
    EXPECT_EQ(calls, (std::vector<char>{'r', 'b', 'b', 'U'}));
}

/** @brief Tests that a stop request in an epoch a loop resumed inside counts no epoch. */
TEST(Small_EpochLoop, AStopRequestInAResumedEpochNamesTheBatchOfThatEpoch)
{
    std::vector<char> calls;
    const StopFromAsk stop(1);

    SA_ASSERT_OK_AND_ASSIGN(const Apps::LoopEnd end,
                            Apps::run_epoch_loop(plan_of(3, 7, 1), ending_steps(calls), &stop));

    EXPECT_EQ(end.epochs, 0);
    EXPECT_EQ(end.next_batch, 2u);
    EXPECT_TRUE(end.interrupted);
}
