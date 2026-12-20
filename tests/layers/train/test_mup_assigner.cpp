/**************************************************************************/
/* test_mup_assigner.cpp                                                  */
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
 * @file test_mup_assigner.cpp
 * @brief Tests the assigner that scales the learning rate of hidden weights by the width.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/train/mup_assigner.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/training_graph.hpp>

#include "named_bindings.hpp"

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::NN::ParameterRole;
    using SushiAI::Test::groups_section;
    using SushiAI::Test::named_binding;
    using SushiAI::Test::span_of;
    using SushiAI::Train::check_mup_options;
    using SushiAI::Train::GroupAssignment;
    using SushiAI::Train::K_MUP_BASE_GROUP;
    using SushiAI::Train::K_MUP_HIDDEN_GROUP;
    using SushiAI::Train::make_mup_assigner;
    using SushiAI::Train::MuPAssigner;
    using SushiAI::Train::MuPOptions;
    using SushiAI::Train::ParameterBinding;
    using SushiAI::Train::ParameterGroupAssigner;

    /** @brief Holds an embedding, a read-in weight, a hidden layer with its bias and scale. */
    const std::vector<ParameterBinding> K_MODEL{
        named_binding("embed.table", ParameterRole::Embedding),
        named_binding("input.weight"),
        named_binding("layers.0.weight"),
        named_binding("layers.0.bias", ParameterRole::Bias),
        named_binding("layers.0.norm.gamma", ParameterRole::Scale),
    };

    /** @brief Returns options of the width 4, whose reciprocal float64 holds exactly. */
    MuPOptions four_times_wider()
    {
        MuPOptions options;
        options.width_mult = 4.0;
        return options;
    }

    /** @brief Returns the assignment of K_MODEL by an assigner over @p options. */
    SushiAI::Result<GroupAssignment> assign_model(MuPOptions options)
    {
        SA_TRY_ASSIGN(const std::unique_ptr<MuPAssigner> assigner,
                      MuPAssigner::make(std::move(options)));
        return assigner->assign(span_of(K_MODEL));
    }

    /** @brief Names a 'parameter_groups' object the factory refuses and what its message names. */
    struct RefusedRow
    {
        const char* name;    /**< Names the row in the test's name. */
        const char* text;    /**< Holds the object as JSON. */
        const char* where;   /**< Holds what the message must name. */
        const char* problem; /**< Holds what the message must say of it. */
    };

    /** @brief Runs one refused object per row. */
    class Small_MuPSectionRefusal : public testing::TestWithParam<RefusedRow> {};
} // namespace

/** @brief Tests that the hidden group takes 1 / width_mult and the base group the scale 1. */
TEST(Small_MuPAssigner, TheHiddenGroupTakesTheReciprocalOfTheWidth)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assign_model(four_times_wider()));

    ASSERT_EQ(assignment.groups.size(), 2u);
    EXPECT_EQ(assignment.groups[K_MUP_HIDDEN_GROUP].lr_scale, 0.25);
    EXPECT_EQ(assignment.groups[K_MUP_BASE_GROUP].lr_scale, 1.0);
}

/** @brief Tests that every weight is hidden and every other role stays at the base rate. */
TEST(Small_MuPAssigner, EveryWeightIsHiddenAndEveryOtherRoleIsNot)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assign_model(four_times_wider()));

    EXPECT_EQ(assignment.group_of,
              (std::vector<std::uint32_t>{K_MUP_BASE_GROUP, K_MUP_HIDDEN_GROUP,
                                          K_MUP_HIDDEN_GROUP, K_MUP_BASE_GROUP,
                                          K_MUP_BASE_GROUP}));
}

/** @brief Tests that a weight a read_in pattern matches stays at the base rate. */
TEST(Small_MuPAssigner, AReadInWeightStaysAtTheBaseRate)
{
    MuPOptions options = four_times_wider();
    options.read_in = {"input.*"};

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assign_model(options));

    EXPECT_EQ(assignment.group_of,
              (std::vector<std::uint32_t>{K_MUP_BASE_GROUP, K_MUP_BASE_GROUP, K_MUP_HIDDEN_GROUP,
                                          K_MUP_BASE_GROUP, K_MUP_BASE_GROUP}));
}

/** @brief Tests that a width of 1 leaves the scale of the hidden group at 1. */
TEST(Small_MuPAssigner, AWidthOfOneLeavesEveryRate)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assign_model(MuPOptions()));

    EXPECT_EQ(assignment.groups[K_MUP_HIDDEN_GROUP].lr_scale, 1.0);
}

/** @brief Tests that a read_in pattern no name matches is refused with the pattern. */
TEST(Small_MuPAssigner, AReadInPatternNoNameMatchesIsRefused)
{
    MuPOptions options = four_times_wider();
    options.read_in = {"patch_embed.*"};

    SA_EXPECT_FAILURE(assign_model(options), StatusCode::InvalidDescription, "read_in",
                      "'patch_embed.*'");
}

/** @brief Tests that the check refuses a width of zero, below zero, infinite and no number. */
TEST(Small_MuPOptions, AWidthThatIsNotPositiveAndFiniteIsRefused)
{
    MuPOptions zero;
    zero.width_mult = 0.0;
    MuPOptions negative;
    negative.width_mult = -2.0;
    MuPOptions infinite;
    infinite.width_mult = std::numeric_limits<double>::infinity();
    MuPOptions nan;
    nan.width_mult = std::numeric_limits<double>::quiet_NaN();

    SA_EXPECT_FAILURE(check_mup_options(zero), StatusCode::InvalidDescription, "width_mult of 0");
    SA_EXPECT_FAILURE(check_mup_options(negative), StatusCode::InvalidDescription, "-2");
    SA_EXPECT_FAILURE(check_mup_options(infinite), StatusCode::InvalidDescription,
                      "not positive and finite");
    SA_EXPECT_FAILURE(check_mup_options(nan), StatusCode::InvalidDescription,
                      "not positive and finite");
}

/** @brief Tests that the check refuses an empty read_in pattern. */
TEST(Small_MuPOptions, AnEmptyReadInPatternIsRefused)
{
    MuPOptions options;
    options.read_in = {""};

    SA_EXPECT_FAILURE(check_mup_options(options), StatusCode::InvalidDescription,
                      "read_in pattern", "empty");
}

/** @brief Tests that an object states the width and the read-in weights of its assigner. */
TEST(Small_MuPSection, AnObjectIsReadIntoItsOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<ParameterGroupAssigner> assigner,
        make_mup_assigner(
            groups_section(R"({"type": "mup", "width_mult": 4, "read_in": ["input.*"]})"),
            "parameter_groups"));

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assigner->assign(span_of(K_MODEL)));
    EXPECT_EQ(assignment.groups[K_MUP_HIDDEN_GROUP].lr_scale, 0.25);
    EXPECT_EQ(assignment.group_of[1], K_MUP_BASE_GROUP);
    EXPECT_EQ(assignment.group_of[2], K_MUP_HIDDEN_GROUP);
}

/** @brief Tests that the factory refuses the object of its row and names the member. */
TEST_P(Small_MuPSectionRefusal, TheObjectIsRefused)
{
    const RefusedRow& row = GetParam();

    SA_EXPECT_FAILURE(make_mup_assigner(groups_section(row.text), "parameter_groups"),
                      StatusCode::InvalidDescription, row.where, row.problem);
}

INSTANTIATE_TEST_SUITE_P(
    Objects, Small_MuPSectionRefusal,
    testing::Values(
        RefusedRow{"AValueThatIsNoObject", R"("mup")", "parameter_groups", "must be an object"},
        RefusedRow{"NoWidth", R"({"type": "mup"})", "parameter_groups", "'width_mult'"},
        RefusedRow{"AWidthThatIsNoNumber", R"({"width_mult": "wide"})",
                   "parameter_groups 'width_mult'", "a number"},
        RefusedRow{"AWidthOfZero", R"({"width_mult": 0})", "parameter_groups",
                   "not positive and finite"},
        RefusedRow{"AReadInThatIsNoArray", R"({"width_mult": 2, "read_in": "input.*"})",
                   "parameter_groups 'read_in'", "an array"},
        RefusedRow{"AnEmptyReadInEntry", R"({"width_mult": 2, "read_in": [""]})",
                   "parameter_groups 'read_in' entry 0", "empty"},
        RefusedRow{"AnUnknownKey", R"({"width_mult": 2, "base_width": 64})", "parameter_groups",
                   "'base_width'"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return std::string(info.param.name); });
