/**************************************************************************/
/* test_role_group_assigner.cpp                                           */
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
 * @file test_role_group_assigner.cpp
 * @brief Tests the assigner that splits the parameters that decay from those that do not.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/role_group_assigner.hpp>
#include <SushiAI/train/training_graph.hpp>

#include "named_bindings.hpp"

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::NN::ParameterRole;
    using SushiAI::Test::groups_section;
    using SushiAI::Test::named_binding;
    using SushiAI::Test::span_of;
    using SushiAI::Train::GroupAssignment;
    using SushiAI::Train::K_DECAYED_ROLE_GROUP;
    using SushiAI::Train::K_UNDECAYED_ROLE_GROUP;
    using SushiAI::Train::ParameterBinding;
    using SushiAI::Train::RoleGroupAssigner;

    /** @brief Holds one binding of each role, the weight first. */
    const std::vector<ParameterBinding> K_ONE_OF_EACH{
        named_binding("0.weight", ParameterRole::Weight),
        named_binding("0.bias", ParameterRole::Bias),
        named_binding("1.gamma", ParameterRole::Scale),
        named_binding("2.table", ParameterRole::Embedding),
    };
} // namespace

/** @brief Tests that the weight is in the decayed group and every other role in the other. */
TEST(Small_RoleGroupAssigner, TheWeightIsApartFromEveryOtherRole)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            RoleGroupAssigner().assign(span_of(K_ONE_OF_EACH)));

    EXPECT_EQ(assignment.group_of,
              (std::vector<std::uint32_t>{K_DECAYED_ROLE_GROUP, K_UNDECAYED_ROLE_GROUP,
                                          K_UNDECAYED_ROLE_GROUP, K_UNDECAYED_ROLE_GROUP}));
}

/** @brief Tests that only the group of the weights decays and neither changes the rate. */
TEST(Small_RoleGroupAssigner, OnlyTheGroupOfTheWeightsDecays)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            RoleGroupAssigner().assign(span_of(K_ONE_OF_EACH)));

    ASSERT_EQ(assignment.groups.size(), 2u);
    EXPECT_TRUE(assignment.groups[K_DECAYED_ROLE_GROUP].decays);
    EXPECT_FALSE(assignment.groups[K_UNDECAYED_ROLE_GROUP].decays);
    EXPECT_EQ(assignment.groups[K_DECAYED_ROLE_GROUP].lr_scale, 1.0);
    EXPECT_EQ(assignment.groups[K_UNDECAYED_ROLE_GROUP].lr_scale, 1.0);
}

/** @brief Tests that a model without parameters still gets both groups. */
TEST(Small_RoleGroupAssigner, NoParameterStillGivesBothGroups)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            RoleGroupAssigner().assign(span_of({})));

    EXPECT_EQ(assignment.groups.size(), 2u);
    EXPECT_TRUE(assignment.group_of.empty());
}

/** @brief Tests that the factory builds an assigner from an object that states its type. */
TEST(Small_RoleGroupSection, AnObjectOfTheTypeBuildsTheAssigner)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<SushiAI::Train::ParameterGroupAssigner> assigner,
        SushiAI::Train::make_role_assigner(groups_section(R"({"type": "role"})"),
                                           "parameter_groups"));

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assigner->assign(span_of(K_ONE_OF_EACH)));
    EXPECT_EQ(assignment.groups.size(), 2u);
}

/** @brief Tests that the factory refuses a key the object does not have. */
TEST(Small_RoleGroupSection, AKeyTheObjectDoesNotHaveIsRefused)
{
    SA_EXPECT_FAILURE(
        SushiAI::Train::make_role_assigner(groups_section(R"({"type": "role", "decay": 0.5})"),
                                           "parameter_groups"),
        StatusCode::InvalidDescription, "parameter_groups", "'decay'");
}
