/**************************************************************************/
/* test_parameter_group.cpp                                               */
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
 * @file test_parameter_group.cpp
 * @brief Tests the checks of a ParameterGroup and the groups an optimizer holds for a list.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <limits>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/parameter_group.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Optim::check_parameter_group;
    using SushiAI::Optim::ParameterGroup;
    using SushiAI::Optim::resolve_parameter_groups;

    /** @brief Names a group the check refuses and the field its message must name. */
    struct RefusedRow
    {
        const char* name;     /**< Names the row in the test's name. */
        ParameterGroup group; /**< Holds the group. */
        const char* needle;   /**< Holds the field the message must name. */
    };

    /** @brief Returns a group that changes nothing but its lr_scale. */
    ParameterGroup scaled(double lr_scale)
    {
        ParameterGroup group;
        group.lr_scale = lr_scale;
        return group;
    }

    /** @brief Returns a group that changes nothing but its weight_decay. */
    ParameterGroup decayed(double weight_decay)
    {
        ParameterGroup group;
        group.weight_decay = weight_decay;
        return group;
    }

    /** @brief Returns a group that changes nothing but its warmup_initial_lr. */
    ParameterGroup starting_at(double rate)
    {
        ParameterGroup group;
        group.warmup_initial_lr = rate;
        return group;
    }

    /** @brief Returns a group that changes nothing but its warmup_momentum. */
    ParameterGroup ramping_from(double momentum)
    {
        ParameterGroup group;
        group.warmup_momentum = momentum;
        return group;
    }

    /** @brief Returns a group that changes nothing but its decay_scale. */
    ParameterGroup decay_scaled(double scale)
    {
        ParameterGroup group;
        group.decay_scale = scale;
        return group;
    }

    /** @brief Runs one refused group per row. */
    class Small_ParameterGroupRefusal : public testing::TestWithParam<RefusedRow> {};
} // namespace

/** @brief Tests that a group as it is declared changes nothing of an update. */
TEST(Small_ParameterGroup, ADeclaredGroupChangesNothing)
{
    const ParameterGroup group;

    EXPECT_EQ(group.lr_scale, 1.0);
    EXPECT_FALSE(group.override_decay);
    EXPECT_TRUE(group.decays);
}

/** @brief Tests that the check accepts a scale and a decay of zero. */
TEST(Small_ParameterGroup, AScaleAndADecayOfZeroAreAccepted)
{
    ParameterGroup frozen = scaled(0.0);
    frozen.weight_decay = 0.0;

    SA_EXPECT_OK(check_parameter_group(frozen, 0));
}

/** @brief Tests that the check refuses the group of its row and names its index and field. */
TEST_P(Small_ParameterGroupRefusal, TheGroupIsRefused)
{
    const RefusedRow& row = GetParam();

    SA_EXPECT_FAILURE(check_parameter_group(row.group, 3), StatusCode::InvalidDescription,
                      "Parameter group 3", row.needle);
}

INSTANTIATE_TEST_SUITE_P(
    Groups, Small_ParameterGroupRefusal,
    testing::Values(
        RefusedRow{"ANegativeScale", scaled(-0.5), "lr_scale of -0.5"},
        RefusedRow{"AnInfiniteScale", scaled(std::numeric_limits<double>::infinity()), "lr_scale"},
        RefusedRow{"AScaleThatIsNoNumber", scaled(std::numeric_limits<double>::quiet_NaN()),
                   "lr_scale"},
        RefusedRow{"ANegativeDecay", decayed(-0.25), "weight_decay of -0.25"},
        RefusedRow{"ADecayThatIsNoNumber", decayed(std::numeric_limits<double>::quiet_NaN()),
                   "weight_decay"},
        RefusedRow{"ANegativeStartRate", starting_at(-1.0), "warmup_initial_lr of -1"},
        RefusedRow{"AStartMomentumOfOne", ramping_from(1.0), "warmup_momentum of 1"},
        RefusedRow{"ANegativeDecayScale", decay_scaled(-2.0), "decay_scale of -2"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return std::string(info.param.name); });

/** @brief Tests that an empty list resolves to one group that changes nothing. */
TEST(Small_ParameterGroup, AnEmptyListResolvesToOneGroupThatChangesNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<ParameterGroup> groups,
                            resolve_parameter_groups({}));

    ASSERT_EQ(groups.size(), 1u);
    EXPECT_EQ(groups[0].lr_scale, 1.0);
    EXPECT_FALSE(groups[0].override_decay);
    EXPECT_TRUE(groups[0].decays);
}

/** @brief Tests that a list of groups resolves to itself, in its order. */
TEST(Small_ParameterGroup, AListResolvesToItselfInOrder)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<ParameterGroup> groups,
                            resolve_parameter_groups({scaled(0.5), scaled(0.25)}));

    ASSERT_EQ(groups.size(), 2u);
    EXPECT_EQ(groups[0].lr_scale, 0.5);
    EXPECT_EQ(groups[1].lr_scale, 0.25);
}

/** @brief Tests that a warmup raises the rate linearly from its first update to 1. */
TEST(Small_ParameterGroup, AWarmupRisesLinearlyFromItsFirstUpdateToOne)
{
    ParameterGroup group;
    group.warmup_from_step = 10;
    group.warmup_steps = 4;

    EXPECT_EQ(SushiAI::Optim::warmup_factor(group, 9), 0.0);
    EXPECT_EQ(SushiAI::Optim::warmup_factor(group, 10), 0.25);
    EXPECT_EQ(SushiAI::Optim::warmup_factor(group, 11), 0.5);
    EXPECT_EQ(SushiAI::Optim::warmup_factor(group, 13), 1.0);
    EXPECT_EQ(SushiAI::Optim::warmup_factor(group, 100), 1.0);
}

/** @brief Tests that a list with a refused group is refused by the index of that group. */
TEST(Small_ParameterGroup, AListWithARefusedGroupNamesItsIndex)
{
    SA_EXPECT_FAILURE(resolve_parameter_groups({scaled(1.0), scaled(-1.0)}),
                      StatusCode::InvalidDescription, "Parameter group 1", "lr_scale");
}
