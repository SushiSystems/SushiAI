/**************************************************************************/
/* test_pattern_group_assigner.cpp                                        */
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
 * @file test_pattern_group_assigner.cpp
 * @brief Tests the assigner that sorts parameters by ordered patterns of their names.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/pattern_group_assigner.hpp>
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
    using SushiAI::Train::GroupRule;
    using SushiAI::Train::K_UNMATCHED_GROUP;
    using SushiAI::Train::make_pattern_assigner;
    using SushiAI::Train::ParameterBinding;
    using SushiAI::Train::ParameterGroupAssigner;
    using SushiAI::Train::PatternGroupAssigner;
    using SushiAI::Train::without_warmup_starts;

    /** @brief Holds a backbone of two parameters and a head of two. */
    const std::vector<ParameterBinding> K_MODEL{
        named_binding("backbone.0.weight"),
        named_binding("backbone.0.bias", ParameterRole::Bias),
        named_binding("head.weight"),
        named_binding("head.bias", ParameterRole::Bias),
    };

    /** @brief Returns a rule over @p match whose group scales the rate by @p lr_scale. */
    GroupRule scaled_rule(std::string match, double lr_scale)
    {
        GroupRule rule;
        rule.match = std::move(match);
        rule.group.lr_scale = lr_scale;
        return rule;
    }

    /** @brief Returns the assignment of K_MODEL by an assigner over @p rules. */
    SushiAI::Result<GroupAssignment> assign_model(std::vector<GroupRule> rules)
    {
        SA_TRY_ASSIGN(const std::unique_ptr<PatternGroupAssigner> assigner,
                      PatternGroupAssigner::make(std::move(rules)));
        return assigner->assign(span_of(K_MODEL));
    }

    /** @brief Names a 'parameter_groups' array the factory refuses and what its message names. */
    struct RefusedRow
    {
        const char* name;    /**< Names the row in the test's name. */
        const char* text;    /**< Holds the array as JSON. */
        const char* where;   /**< Holds what the message must name. */
        const char* problem; /**< Holds what the message must say of it. */
    };

    /** @brief Runs one refused array per row. */
    class Small_PatternGroupSectionRefusal : public testing::TestWithParam<RefusedRow> {};
} // namespace

/** @brief Tests that a parameter takes the group of the rule its name matches. */
TEST(Small_PatternGroupAssigner, AParameterTakesTheGroupOfItsRule)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assign_model({scaled_rule("backbone.*", 0.125)}));

    EXPECT_EQ(assignment.group_of,
              (std::vector<std::uint32_t>{1, 1, K_UNMATCHED_GROUP, K_UNMATCHED_GROUP}));
}

/** @brief Tests that the unmatched group comes first and changes nothing. */
TEST(Small_PatternGroupAssigner, TheUnmatchedGroupComesFirstAndChangesNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assign_model({scaled_rule("backbone.*", 0.125)}));

    ASSERT_EQ(assignment.groups.size(), 2u);
    EXPECT_EQ(assignment.groups[K_UNMATCHED_GROUP].lr_scale, 1.0);
    EXPECT_FALSE(assignment.groups[K_UNMATCHED_GROUP].override_decay);
    EXPECT_TRUE(assignment.groups[K_UNMATCHED_GROUP].decays);
    EXPECT_EQ(assignment.groups[1].lr_scale, 0.125);
}

/** @brief Tests that the first of two rules a name matches takes the parameter. */
TEST(Small_PatternGroupAssigner, TheFirstMatchingRuleWins)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const GroupAssignment assignment,
        assign_model({scaled_rule("*.bias", 0.5), scaled_rule("backbone.*", 0.125)}));

    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{2, 1, K_UNMATCHED_GROUP, 1}));
}

/** @brief Tests that no rule leaves every parameter in the unmatched group. */
TEST(Small_PatternGroupAssigner, NoRuleLeavesEveryParameterUnmatched)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assign_model({}));

    EXPECT_EQ(assignment.groups.size(), 1u);
    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>(4, K_UNMATCHED_GROUP)));
}

/** @brief Tests that a rule no name matches is refused by its index and its pattern. */
TEST(Small_PatternGroupAssigner, ARuleNoNameMatchesIsRefused)
{
    SA_EXPECT_FAILURE(assign_model({scaled_rule("backbone.*", 0.5), scaled_rule("neck.*", 0.5)}),
                      StatusCode::InvalidDescription, "rule 1", "'neck.*'",
                      "takes no parameter");
}

/** @brief Tests that a rule an earlier rule leaves nothing to is refused. */
TEST(Small_PatternGroupAssigner, ARuleAnEarlierRuleShadowsIsRefused)
{
    SA_EXPECT_FAILURE(assign_model({scaled_rule("*", 0.5), scaled_rule("head.*", 0.25)}),
                      StatusCode::InvalidDescription, "rule 1", "'head.*'", "an earlier rule");
}

/** @brief Tests that a rule with an empty pattern is refused when the assigner is built. */
TEST(Small_PatternGroupRules, AnEmptyPatternIsRefused)
{
    SA_EXPECT_FAILURE(PatternGroupAssigner::make(
                          {scaled_rule("head.*", 1.0), scaled_rule("", 1.0)}),
                      StatusCode::InvalidDescription, "Parameter group rule 1", "'match'",
                      "empty");
}

/** @brief Tests that a rule whose group the group check refuses is refused by its index. */
TEST(Small_PatternGroupRules, AGroupTheCheckRefusesIsRefused)
{
    SA_EXPECT_FAILURE(PatternGroupAssigner::make({scaled_rule("head.*", -2.0)}),
                      StatusCode::InvalidDescription, "Parameter group rule 0", "lr_scale");
}

/** @brief Tests that the rules an assigner holds are the ones it was built over, in order. */
TEST(Small_PatternGroupRules, TheAssignerHoldsItsRulesInOrder)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<PatternGroupAssigner> assigner,
        PatternGroupAssigner::make({scaled_rule("a.*", 0.5), scaled_rule("b.*", 0.25)}));

    ASSERT_EQ(assigner->rules().size(), 2u);
    EXPECT_EQ(assigner->rules()[0].match, "a.*");
    EXPECT_EQ(assigner->rules()[1].group.lr_scale, 0.25);
}

/** @brief Tests that an array of rules is read into groups of the stated scales. */
TEST(Small_PatternGroupSection, AnArrayIsReadIntoItsRules)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<ParameterGroupAssigner> assigner,
        make_pattern_assigner(
            groups_section(R"([{"match": "backbone.*", "lr_scale": 0.125},
                               {"match": "head.bias", "decays": false}])"),
            "parameter_groups"));

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assigner->assign(span_of(K_MODEL)));
    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{1, 1, K_UNMATCHED_GROUP, 2}));
    EXPECT_EQ(assignment.groups[1].lr_scale, 0.125);
    EXPECT_FALSE(assignment.groups[2].decays);
}

/** @brief Tests that a stated weight_decay overrides the optimizer's and an absent one does not. */
TEST(Small_PatternGroupSection, AStatedDecayOverridesAndAnAbsentOneDoesNot)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<ParameterGroupAssigner> assigner,
        make_pattern_assigner(
            groups_section(R"([{"match": "backbone.*", "weight_decay": 0.25},
                               {"match": "head.*", "lr_scale": 2}])"),
            "parameter_groups"));

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assigner->assign(span_of(K_MODEL)));
    EXPECT_TRUE(assignment.groups[1].override_decay);
    EXPECT_EQ(assignment.groups[1].weight_decay, 0.25);
    EXPECT_FALSE(assignment.groups[2].override_decay);
    EXPECT_EQ(assignment.groups[2].lr_scale, 2.0);
}

/** @brief Tests that the factory refuses the array of its row and names the entry. */
TEST_P(Small_PatternGroupSectionRefusal, TheArrayIsRefused)
{
    const RefusedRow& row = GetParam();

    SA_EXPECT_FAILURE(make_pattern_assigner(groups_section(row.text), "parameter_groups"),
                      StatusCode::InvalidDescription, row.where, row.problem);
}

INSTANTIATE_TEST_SUITE_P(
    Arrays, Small_PatternGroupSectionRefusal,
    testing::Values(
        RefusedRow{"AnEntryThatIsNoObject", R"(["backbone.*"])", "parameter_groups entry 0",
                   "must be an object"},
        RefusedRow{"AValueThatIsNoArray", R"({"match": "a"})", "parameter_groups",
                   "must be an array"},
        RefusedRow{"AnEntryWithoutAMatch", R"([{"lr_scale": 0.5}])", "parameter_groups entry 0",
                   "'match'"},
        RefusedRow{"AMatchThatIsNoString", R"([{"match": 3}])",
                   "parameter_groups entry 0 'match'", "a string"},
        RefusedRow{"AnUnknownKey", R"([{"match": "a", "momentum": 0.9}])",
                   "parameter_groups entry 0", "'momentum'"},
        RefusedRow{"AScaleThatIsNoNumber", R"([{"match": "a"}, {"match": "b", "lr_scale": "x"}])",
                   "parameter_groups entry 1 'lr_scale'", "a number"},
        RefusedRow{"ADecaysThatIsNoBoolean", R"([{"match": "a", "decays": 1}])",
                   "parameter_groups entry 0 'decays'", "a boolean"},
        RefusedRow{"ANegativeScale", R"([{"match": "a", "lr_scale": -1}])",
                   "Parameter group rule 0", "lr_scale"},
        RefusedRow{"AnEmptyMatch", R"([{"match": ""}])", "Parameter group rule 0", "empty"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return std::string(info.param.name); });

/** @brief Tests that the start rate a rule states reaches its group. */
TEST(Small_PatternGroupSection, AStatedStartRateReachesTheGroupOfItsRule)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<ParameterGroupAssigner> assigner,
        make_pattern_assigner(
            groups_section(R"([{"match": "*.bias", "warmup_initial_lr": 0.125}])"),
            "parameter_groups"));

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assigner->assign(span_of(K_MODEL)));
    EXPECT_EQ(assignment.groups[1].warmup_initial_lr, 0.125);
    EXPECT_EQ(assignment.groups[K_UNMATCHED_GROUP].warmup_initial_lr, 0.0);
}

/** @brief Tests that rules taken for a run that ramps nothing lose their start rates alone. */
TEST(Small_PatternGroupSection, RulesWithoutWarmupStartsKeepTheirOtherKeys)
{
    const SushiAI::Config::Value stripped = without_warmup_starts(
        groups_section(R"([{"match": "*", "lr_scale": 2, "warmup_initial_lr": 0.1}])"));

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<SushiAI::Config::Value>& rules,
                            stripped.as_array("parameter_groups"));
    ASSERT_EQ(rules.size(), 1u);
    EXPECT_TRUE(rules.front().has("lr_scale"));
    EXPECT_FALSE(rules.front().has("warmup_initial_lr"));
}

/** @brief Tests that a section of another form than an array of rules is returned as it is. */
TEST(Small_PatternGroupSection, ASectionThatIsNoArrayKeepsItsMembers)
{
    const SushiAI::Config::Value stripped =
        without_warmup_starts(groups_section(R"({"type": "llrd", "decay": 0.75})"));

    EXPECT_TRUE(stripped.has("decay"));
}
