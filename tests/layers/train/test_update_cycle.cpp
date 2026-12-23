/**************************************************************************/
/* test_update_cycle.cpp                                                  */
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
 * @file test_update_cycle.cpp
 * @brief Tests UpdateCycle: which batch closes an update, and where one opens.
 * @author Mustafa Garip
 * @see tests/layers/train/test_update_cycle.md
 */

#include <cstddef>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/update_cycle.hpp>

using namespace SushiAI;
using Train::UpdateCycle;

namespace
{
    /**
     * @brief Runs an epoch of @p batches through @p cycle.
     * @return The index of each batch that closed an update.
     */
    std::vector<std::size_t> closing_batches(UpdateCycle& cycle, std::size_t batches)
    {
        std::vector<std::size_t> closing;
        for (std::size_t index = 0; index < batches; ++index)
        {
            if (cycle.closes_update(index + 1 == batches))
                closing.push_back(index);
        }

        return closing;
    }
} // namespace

/** @brief Tests that a count of one batch closes an update behind every batch. */
TEST(Small_UpdateCycle, OneBatchPerUpdateClosesBehindEveryBatch)
{
    UpdateCycle cycle(1);

    EXPECT_THAT(closing_batches(cycle, 3), ::testing::ElementsAre(0u, 1u, 2u));
}

/** @brief Tests that an update closes behind the batch that fills the count. */
TEST(Small_UpdateCycle, AnUpdateClosesBehindTheBatchThatFillsTheCount)
{
    UpdateCycle cycle(2);

    EXPECT_THAT(closing_batches(cycle, 4), ::testing::ElementsAre(1u, 3u));
}

/** @brief Tests that the last batch of an epoch closes an update over what is left. */
TEST(Small_UpdateCycle, TheLastBatchOfAnEpochClosesWhatIsLeftOver)
{
    UpdateCycle cycle(4);

    EXPECT_THAT(closing_batches(cycle, 6), ::testing::ElementsAre(3u, 5u));
}

/** @brief Tests that the count starts again in the epoch behind a short update. */
TEST(Small_UpdateCycle, TheCountStartsAgainBehindAShortUpdate)
{
    UpdateCycle cycle(4);
    (void)closing_batches(cycle, 6);

    EXPECT_THAT(closing_batches(cycle, 6), ::testing::ElementsAre(3u, 5u));
}

/** @brief Tests that an update is open from its first batch until the batch that closes it. */
TEST(Small_UpdateCycle, AnUpdateOpensAtTheBatchBehindAClose)
{
    UpdateCycle cycle(2);
    const bool before_first = cycle.opens_update();
    const bool first_closes = cycle.closes_update(false);
    const bool before_second = cycle.opens_update();
    const bool second_closes = cycle.closes_update(false);

    EXPECT_TRUE(before_first);
    EXPECT_FALSE(first_closes);
    EXPECT_FALSE(before_second);
    EXPECT_TRUE(second_closes);
    EXPECT_TRUE(cycle.opens_update());
}

/** @brief Tests that the cycle reports the batches its open update has read. */
TEST(Small_UpdateCycle, ThePendingCountFollowsTheOpenUpdate)
{
    UpdateCycle cycle(3);
    (void)cycle.closes_update(false);
    (void)cycle.closes_update(false);

    EXPECT_EQ(cycle.pending(), 2u);
    EXPECT_EQ(cycle.batches_per_update(), 3u);
}

/** @brief Tests that an update of no batch is refused. */
TEST(Small_UpdateCycle, NoBatchPerUpdateIsRefused)
{
    SA_EXPECT_FAILURE(Train::check_batches_per_update(0), StatusCode::InvalidDescription,
                      "at least one batch");
}

/** @brief Tests that a positive count passes the check. */
TEST(Small_UpdateCycle, APositiveCountPassesTheCheck)
{
    SA_EXPECT_OK(Train::check_batches_per_update(1));
}

/** @brief Tests that a cycle of no batch stops the process. */
TEST(Medium_UpdateCycleFatal, ACycleOfNoBatchIsFatal)
{
    SA_EXPECT_FATAL(UpdateCycle(0), "at least one batch");
}
