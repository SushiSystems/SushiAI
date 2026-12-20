/**************************************************************************/
/* test_parameter_group_registry.cpp                                      */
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
 * @file test_parameter_group_registry.cpp
 * @brief Tests the reader of the 'parameter_groups' value of a training file.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/parameter_group_registry.hpp>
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
    using SushiAI::Train::ParameterBinding;
    using SushiAI::Train::ParameterGroupAssigner;
    using SushiAI::Train::read_parameter_groups;

    /** @brief Holds two blocks with a bias and a head. */
    const std::vector<ParameterBinding> K_MODEL{
        named_binding("layers.0.weight"),
        named_binding("layers.1.weight"),
        named_binding("layers.1.bias", ParameterRole::Bias),
        named_binding("head.weight"),
    };

    /** @brief Returns the assignment of K_MODEL by the assigner @p section states. */
    SushiAI::Result<GroupAssignment> assign_model(const SushiAI::Config::Value& section)
    {
        SA_TRY_ASSIGN(const std::unique_ptr<ParameterGroupAssigner> assigner,
                      read_parameter_groups(section));
        return assigner->assign(span_of(K_MODEL));
    }

    /** @brief Names a 'parameter_groups' value the reader refuses and what its message names. */
    struct RefusedRow
    {
        const char* name;    /**< Names the row in the test's name. */
        const char* text;    /**< Holds the value as JSON. */
        const char* where;   /**< Holds what the message must name. */
        const char* problem; /**< Holds what the message must say of it. */
    };

    /** @brief Runs one refused value per row. */
    class Small_ParameterGroupsRefusal : public testing::TestWithParam<RefusedRow> {};

    /** @brief Runs one row of the registry per case. */
    class Small_ParameterGroupsRegistry
        : public testing::TestWithParam<SushiAI::Train::GroupAssignerEntry> {};

    /** @brief Returns how many rows of the registry state @p type. */
    std::ptrdiff_t rows_of_type(std::string_view type)
    {
        return std::count_if(SushiAI::Train::K_GROUP_ASSIGNER_REGISTRY.begin(),
                             SushiAI::Train::K_GROUP_ASSIGNER_REGISTRY.end(),
                             [type](const SushiAI::Train::GroupAssignerEntry& row)
        {
            return row.type == type;
        });
    }
} // namespace

/** @brief Tests that a file without the key sorts its parameters by role. */
TEST(Small_ParameterGroupsSection, AnAbsentValueSortsByRole)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assign_model(SushiAI::Config::Value()));

    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{0, 0, 1, 0}));
    EXPECT_FALSE(assignment.groups[1].decays);
}

/** @brief Tests that an array is read as ordered pattern rules. */
TEST(Small_ParameterGroupsSection, AnArrayIsReadAsPatternRules)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const GroupAssignment assignment,
        assign_model(groups_section(R"([{"match": "layers.*", "lr_scale": 0.5}])")));

    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{1, 1, 1, 0}));
    EXPECT_EQ(assignment.groups[1].lr_scale, 0.5);
}

/** @brief Tests that an object of the type "llrd" is read as a layer decay. */
TEST(Small_ParameterGroupsSection, AnObjectOfTheTypeLlrdIsALayerDecay)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const GroupAssignment assignment,
        assign_model(groups_section(R"({"type": "llrd", "decay": 0.5})")));

    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{1, 2, 2, 3}));
    EXPECT_EQ(assignment.groups[1].lr_scale, 0.25);
}

/** @brief Tests that an object of the type "mup" is read as a width scaling. */
TEST(Small_ParameterGroupsSection, AnObjectOfTheTypeMupIsAWidthScaling)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const GroupAssignment assignment,
        assign_model(groups_section(R"({"type": "mup", "width_mult": 2})")));

    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{1, 1, 0, 1}));
    EXPECT_EQ(assignment.groups[1].lr_scale, 0.5);
}

/** @brief Tests that an object of the type "role" sorts as an absent value does. */
TEST(Small_ParameterGroupsSection, AnObjectOfTheTypeRoleSortsByRole)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assign_model(groups_section(R"({"type": "role"})")));

    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{0, 0, 1, 0}));
}

/** @brief Tests that the row has a factory and a type no other row of the registry has. */
TEST_P(Small_ParameterGroupsRegistry, ARowHasAFactoryAndATypeOfItsOwn)
{
    EXPECT_NE(GetParam().make, nullptr);
    EXPECT_EQ(rows_of_type(GetParam().type), 1);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_ParameterGroupsRegistry,
                         testing::ValuesIn(SushiAI::Train::K_GROUP_ASSIGNER_REGISTRY));

/** @brief Tests that the reader refuses the value of its row and names what is wrong. */
TEST_P(Small_ParameterGroupsRefusal, TheValueIsRefused)
{
    const RefusedRow& row = GetParam();

    SA_EXPECT_FAILURE(read_parameter_groups(groups_section(row.text)),
                      StatusCode::InvalidDescription, row.where, row.problem);
}

INSTANTIATE_TEST_SUITE_P(
    Values, Small_ParameterGroupsRefusal,
    testing::Values(
        RefusedRow{"AString", R"("llrd")", "parameter_groups",
                   "must be an array or an object, but it is a string"},
        RefusedRow{"ANumber", "0.5", "parameter_groups", "a number"},
        RefusedRow{"AnObjectWithoutAType", R"({"decay": 0.5})", "parameter_groups", "'type'"},
        RefusedRow{"ATypeThatIsNoString", R"({"type": 3})", "parameter_groups 'type'",
                   "a string"},
        RefusedRow{"ATypeNoRowHolds", R"({"type": "depth"})", "'depth'",
                   "'role', 'llrd', 'mup'"},
        RefusedRow{"AKeyOfAnotherType", R"({"type": "mup", "width_mult": 2, "decay": 0.5})",
                   "parameter_groups", "'decay'"},
        RefusedRow{"AnArrayEntryTheRulesRefuse", R"([{"lr_scale": 0.5}])",
                   "parameter_groups entry 0", "'match'"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return std::string(info.param.name); });
