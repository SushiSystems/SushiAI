/**************************************************************************/
/* test_freeze_phases.cpp                                                 */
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
 * @file test_freeze_phases.cpp
 * @brief Tests the split of a run at its thaws and the warmup groups of thawed slots.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/train/freeze_phases.hpp>
#include <SushiAI/train/freeze_rules.hpp>

using namespace SushiAI;

namespace
{
    /** @brief Returns the rules: stem thaws at 2, head.bias at 4, body never. */
    std::vector<Train::FreezeRule> rules()
    {
        return {{"stem.*", 2, 8}, {"head.bias", 4, 0}, {"body.*", std::nullopt, 0}};
    }

    /** @brief Views @p held as the span the queries take. */
    SushiRuntime::span<const Train::FreezeRule> span_of(const std::vector<Train::FreezeRule>& held)
    {
        return SushiRuntime::span<const Train::FreezeRule>(held.data(), held.size());
    }

    /** @brief Returns a slot named @p name in group 0, with no tensors. */
    Optim::ParameterSlot slot_named(const char* name)
    {
        Optim::ParameterSlot slot;
        slot.name = name;
        return slot;
    }
}

/** @brief Tests that a run is cut at each thaw strictly inside it. */
TEST(Small_FreezePhases, ARunIsCutAtEachThawInsideIt)
{
    const std::vector<Train::FreezeRule> held = rules();

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<Train::FreezePhase> phases,
                            Train::plan_freeze_phases(span_of(held), 1, 5));

    ASSERT_EQ(phases.size(), 3u);
    EXPECT_EQ(phases[0].first_epoch, 1);
    EXPECT_EQ(phases[0].end_epoch, 2);
    EXPECT_EQ(phases[1].end_epoch, 4);
    EXPECT_EQ(phases[2].end_epoch, 6);
}

/** @brief Tests that a run that starts at or after every thaw is one phase. */
TEST(Small_FreezePhases, ARunPastEveryThawIsOnePhase)
{
    const std::vector<Train::FreezeRule> held = rules();

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<Train::FreezePhase> phases,
                            Train::plan_freeze_phases(span_of(held), 4, 3));

    ASSERT_EQ(phases.size(), 1u);
    EXPECT_EQ(phases[0].first_epoch, 4);
    EXPECT_EQ(phases[0].end_epoch, 7);
}

/** @brief Tests that two epochs share a stage exactly when no rule thaws between them. */
TEST(Small_FreezePhases, TheStageChangesAtEachThaw)
{
    const std::vector<Train::FreezeRule> held = rules();

    EXPECT_EQ(Train::freeze_stage_at(span_of(held), 0), Train::freeze_stage_at(span_of(held), 1));
    EXPECT_NE(Train::freeze_stage_at(span_of(held), 1), Train::freeze_stage_at(span_of(held), 2));
    EXPECT_EQ(Train::freeze_stage_at(span_of(held), 2), Train::freeze_stage_at(span_of(held), 3));
    EXPECT_NE(Train::freeze_stage_at(span_of(held), 3), Train::freeze_stage_at(span_of(held), 4));
}

/** @brief Tests that a thawed slot moves to a copy of its group that warms up from its thaw. */
TEST(Small_FreezePhases, AThawedSlotMovesToAGroupThatWarmsUpFromItsThaw)
{
    const std::vector<Train::FreezeRule> held = rules();
    std::vector<Optim::ParameterSlot> slots{slot_named("stem.weight"), slot_named("stem.bias"),
                                            slot_named("head.bias"), slot_named("head.weight")};
    std::vector<Optim::ParameterGroup> groups(1);
    groups[0].lr_scale = 0.5;

    SA_EXPECT_OK(Train::add_thaw_warmup(
        span_of(held), 4, 10, SushiRuntime::span<Optim::ParameterSlot>(slots.data(), slots.size()),
        groups));

    ASSERT_EQ(groups.size(), 2u);
    EXPECT_EQ(groups[1].lr_scale, 0.5);
    EXPECT_EQ(groups[1].warmup_from_step, 20u);
    EXPECT_EQ(groups[1].warmup_steps, 8u);
    EXPECT_EQ(slots[0].group_id, 1u);
    EXPECT_EQ(slots[1].group_id, 1u);
    EXPECT_EQ(slots[2].group_id, 0u);
    EXPECT_EQ(slots[3].group_id, 0u);
}

/** @brief Tests that a thawed slot's group ramps its rate from 0 and no momentum. */
TEST(Small_FreezePhases, AThawedGroupRampsOnlyItsRateFromZero)
{
    const std::vector<Train::FreezeRule> held = rules();
    std::vector<Optim::ParameterSlot> slots{slot_named("stem.weight")};
    std::vector<Optim::ParameterGroup> groups(1);
    groups[0].warmup_initial_lr = 0.1;
    groups[0].warmup_momentum = 0.8;

    SA_EXPECT_OK(Train::add_thaw_warmup(
        span_of(held), 2, 10, SushiRuntime::span<Optim::ParameterSlot>(slots.data(), slots.size()),
        groups));

    ASSERT_EQ(groups.size(), 2u);
    EXPECT_EQ(groups[1].warmup_initial_lr, 0.0);
    EXPECT_FALSE(groups[1].warmup_momentum.has_value());
}
