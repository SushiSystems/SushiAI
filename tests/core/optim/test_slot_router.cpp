/**************************************************************************/
/* test_slot_router.cpp                                                   */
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
 * @file test_slot_router.cpp
 * @brief Tests the rules that give parameter slots to the parts of a composite optimizer.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/slot_router.hpp>
#include <SushiAI/shape/shape.hpp>

using namespace SushiAI;
using Optim::ParameterSlot;
using Optim::SlotRule;

namespace
{
    /** @brief Provides the host backend and slots that are named and shaped. */
    class SlotRouterTest
    {
        protected:
            /**
             * @brief Returns a float32 slot named @p name whose tensors have @p extents.
             * @param stated The layer shape the binder states; empty for none.
             */
            ParameterSlot make_slot(std::string name, const std::vector<int64_t>& extents,
                                    const std::vector<int64_t>& stated = {})
            {
                const SushiRuntime::span<const int64_t> shape(extents.data(), extents.size());
                ParameterSlot slot;
                slot.name = std::move(name);
                slot.parameter = SushiAI::Test::require_value(
                    allocate_tensor(backend.engine(), shape, DType::Float32));
                slot.gradient = SushiAI::Test::require_value(
                    allocate_tensor(backend.engine(), shape, DType::Float32));

                if (!stated.empty())
                    slot.original_shape = SushiAI::Test::require_value(Shape::make(
                        SushiRuntime::span<const int64_t>(stated.data(), stated.size())));

                return slot;
            }

            /** @brief Returns the four slots of a small model: a body, a head and a table. */
            std::vector<ParameterSlot> model_slots()
            {
                return {make_slot("body.weight", {2, 3}), make_slot("body.bias", {2}),
                        make_slot("head.weight", {3, 2}), make_slot("embed.weight", {4, 2})};
            }

            /** @brief Returns the rule each slot of @p slots goes to under @p rules. */
            Result<std::vector<std::size_t>> route(const std::vector<ParameterSlot>& slots,
                                                   const std::vector<SlotRule>& rules)
            {
                return Optim::route_slots(
                    SushiRuntime::span<const ParameterSlot>(slots.data(), slots.size()),
                    SushiRuntime::span<const SlotRule>(rules.data(), rules.size()));
            }

            /** @brief Returns the configuration value @p text spells. */
            static Config::Value entry(std::string_view text)
            {
                return SushiAI::Test::require_value(Config::parse_json(text, "<test>"));
            }

            /** @brief Holds the host adapter the slots allocate from. */
            HostExecutionBackend backend;
    };

    /** @brief Provides the slots to the cases that take no row. */
    class Small_SlotRouter : public SlotRouterTest, public ::testing::Test
    {

    };

    /** @brief Names a rule, a slot and whether the rule takes the slot. */
    struct TakeRow
    {
        const char* name;                 /**< What the row is called in a test's name. */
        std::string match;                /**< The rule's pattern. */
        std::vector<std::string> exclude; /**< The rule's excluded patterns. */
        std::int32_t min_rank;            /**< The rule's least rank. */
        std::string slot;                 /**< The slot's name. */
        std::vector<int64_t> extents;     /**< The extents of the slot's tensor. */
        std::vector<int64_t> stated;      /**< The stated layer shape; empty for none. */
        bool taken;                       /**< Whether the rule takes the slot. */
    };

    /** @brief Provides the slots to each take row. */
    class Small_SlotRule : public SlotRouterTest, public ::testing::TestWithParam<TakeRow>
    {

    };

    /** @brief Names a row's test by the row's own name. */
    std::string take_row_name(const ::testing::TestParamInfo<TakeRow>& info)
    {
        return info.param.name;
    }

    /** @brief Names an entry that read_slot_rule() refuses and what its failure says. */
    struct RefusedRow
    {
        const char* name;   /**< What the row is called in a test's name. */
        const char* text;   /**< The entry, as JSON. */
        const char* needle; /**< What the failure names. */
    };

    /** @brief Provides the parser to each refused row. */
    class Small_SlotRuleRefused : public SlotRouterTest,
                                  public ::testing::TestWithParam<RefusedRow>
    {

    };

    /** @brief Names a row's test by the row's own name. */
    std::string refused_row_name(const ::testing::TestParamInfo<RefusedRow>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that a rule takes a slot exactly when its three conditions hold for it. */
TEST_P(Small_SlotRule, ARuleTakesTheSlotsItsConditionsHoldFor)
{
    const TakeRow& row = GetParam();
    SlotRule rule;
    rule.match = row.match;
    rule.exclude = row.exclude;
    rule.min_rank = row.min_rank;

    const ParameterSlot slot = make_slot(row.slot, row.extents, row.stated);

    EXPECT_EQ(Optim::takes_slot(rule, slot), row.taken);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_SlotRule,
    ::testing::Values(
        TakeRow{"ARuleWithNoConditionTakesAnySlot", "*", {}, 0, "body.bias", {4}, {}, true},
        TakeRow{"AMatchTakesTheNameItMatches", "head.*", {}, 0, "head.weight", {3, 2}, {}, true},
        TakeRow{"AMatchLeavesAnotherName", "head.*", {}, 0, "body.weight", {3, 2}, {}, false},
        TakeRow{"AnExcludedNameIsLeft", "*", {"*.bias", "*embed*"}, 0, "tok.embed.weight",
                {4, 2}, {}, false},
        TakeRow{"ANameNoExclusionMatchesIsTaken", "*", {"*.bias", "*embed*"}, 0, "body.weight",
                {4, 2}, {}, true},
        TakeRow{"ALowerRankIsLeft", "*", {}, 2, "body.bias", {6}, {}, false},
        TakeRow{"TheRankOfTheTensorCounts", "*", {}, 2, "body.weight", {2, 3}, {}, true},
        TakeRow{"TheStatedShapeGivesTheRank", "*", {}, 4, "conv.weight", {12}, {2, 1, 3, 2},
                true},
        TakeRow{"AStatedShapeOfALowerRankIsLeft", "*", {}, 2, "flat.weight", {2, 3}, {6},
                false}),
    take_row_name);

/** @brief Tests that the rank of a slot is its stated layer rank, else its tensor's. */
TEST_F(Small_SlotRouter, TheLayerRankIsTheStatedOneOrTheTensors)
{
    EXPECT_EQ(Optim::slot_layer_rank(make_slot("a", {2, 3})), 2);
    EXPECT_EQ(Optim::slot_layer_rank(make_slot("b", {12}, {2, 1, 3, 2})), 4);
}

/** @brief Tests that an entry that states the three keys gives a rule that holds them. */
TEST_F(Small_SlotRouter, AnEntryStatesItsRule)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const SlotRule rule,
        Optim::read_slot_rule(
            entry(R"({"match": "body.*", "exclude": ["*.bias", "*norm*"], "min_rank": 2})"),
            "part 0"));

    EXPECT_EQ(rule.match, "body.*");
    EXPECT_THAT(rule.exclude, ::testing::ElementsAre("*.bias", "*norm*"));
    EXPECT_EQ(rule.min_rank, 2);
}

/** @brief Tests that an entry that states no key gives the rule that takes every slot. */
TEST_F(Small_SlotRouter, AnEntryWithNoKeyTakesEverySlot)
{
    SA_ASSERT_OK_AND_ASSIGN(const SlotRule rule, Optim::read_slot_rule(entry("{}"), "part 0"));

    EXPECT_EQ(rule.match, "*");
    EXPECT_TRUE(rule.exclude.empty());
    EXPECT_EQ(rule.min_rank, 0);
}

/** @brief Tests that an entry with a key of the wrong kind or range is refused by its name. */
TEST_P(Small_SlotRuleRefused, AnEntryThatCannotBeARuleIsRefused)
{
    SA_EXPECT_FAILURE(Optim::read_slot_rule(entry(GetParam().text), "part 3"),
                      StatusCode::InvalidDescription, "part 3", GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_SlotRuleRefused,
    ::testing::Values(
        RefusedRow{"AMatchThatIsNoString", R"({"match": 4})", "'match'"},
        RefusedRow{"AnEmptyMatch", R"({"match": ""})", "'match' is empty"},
        RefusedRow{"AnExcludeThatIsNoList", R"({"exclude": "*.bias"})", "'exclude'"},
        RefusedRow{"AnExcludedEntryThatIsNoString", R"({"exclude": ["a", 2]})", "entry 1"},
        RefusedRow{"AnEmptyExcludedPattern", R"({"exclude": [""]})", "'exclude' is empty"},
        RefusedRow{"AMinRankThatIsNoInteger", R"({"min_rank": "two"})", "'min_rank'"},
        RefusedRow{"ANegativeMinRank", R"({"min_rank": -1})", "'min_rank' must lie in [0,"},
        RefusedRow{"AMinRankAboveAnyShape", R"({"min_rank": 99})",
                   "'min_rank' must lie in [0,"}),
    refused_row_name);

/** @brief Tests that a rule made by hand with a negative rank is refused. */
TEST_F(Small_SlotRouter, ARuleWithANegativeRankIsRefused)
{
    SlotRule rule;
    rule.min_rank = -2;

    SA_EXPECT_FAILURE(Optim::check_slot_rule(rule, "part 1"), StatusCode::InvalidDescription,
                      "part 1 'min_rank'", "at least 0", "-2");
}

/** @brief Tests that every slot goes to the first rule that takes it. */
TEST_F(Small_SlotRouter, EverySlotGoesToTheFirstRuleThatTakesIt)
{
    SlotRule matrices;
    matrices.min_rank = 2;
    matrices.exclude = {"embed.*", "head.*"};

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<std::size_t> routed,
                            route(model_slots(), {matrices, SlotRule()}));

    EXPECT_THAT(routed, ::testing::ElementsAre(0u, 1u, 1u, 1u));
}

/** @brief Tests that a slot no rule takes is refused by its name. */
TEST_F(Small_SlotRouter, ASlotNoRuleTakesIsRefused)
{
    SlotRule body;
    body.match = "body.*";

    SA_EXPECT_FAILURE(route(model_slots(), {body}), StatusCode::InvalidDescription,
                      "no rule takes parameter 'head.weight'");
}

/** @brief Tests that a rule every slot of which an earlier rule took is refused. */
TEST_F(Small_SlotRouter, ARuleThatTakesNoSlotIsRefused)
{
    SlotRule head;
    head.match = "head.*";

    SA_EXPECT_FAILURE(route(model_slots(), {SlotRule(), head}), StatusCode::InvalidDescription,
                      "rule 1 takes no parameter");
}

/** @brief Tests that routing with no rule is refused. */
TEST_F(Small_SlotRouter, NoRuleIsRefused)
{
    SA_EXPECT_FAILURE(route(model_slots(), {}), StatusCode::InvalidDescription,
                      "at least one rule");
}
