/**************************************************************************/
/* test_layer_decay_assigner.cpp                                          */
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
 * @file test_layer_decay_assigner.cpp
 * @brief Tests the assigner that lowers the learning rate of a block by its depth.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/train/layer_decay_assigner.hpp>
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
    using SushiAI::Train::block_index_of;
    using SushiAI::Train::check_layer_decay_options;
    using SushiAI::Train::GroupAssignment;
    using SushiAI::Train::LayerDecayAssigner;
    using SushiAI::Train::LayerDecayOptions;
    using SushiAI::Train::make_layer_decay_assigner;
    using SushiAI::Train::ParameterBinding;
    using SushiAI::Train::ParameterGroupAssigner;

    /** @brief Holds an embedding, two blocks and a head: L is 2. */
    const std::vector<ParameterBinding> K_MODEL{
        named_binding("embed.table", ParameterRole::Embedding),
        named_binding("layers.0.weight"),
        named_binding("layers.1.weight"),
        named_binding("layers.1.bias", ParameterRole::Bias),
        named_binding("head.weight"),
    };

    /** @brief Returns options of the decay 0.5, every factor of which float64 holds exactly. */
    LayerDecayOptions half_decay()
    {
        LayerDecayOptions options;
        options.decay = 0.5;
        return options;
    }

    /** @brief Returns the assignment of K_MODEL by an assigner over @p options. */
    SushiAI::Result<GroupAssignment> assign_model(LayerDecayOptions options)
    {
        SA_TRY_ASSIGN(const std::unique_ptr<LayerDecayAssigner> assigner,
                      LayerDecayAssigner::make(std::move(options)));
        return assigner->assign(span_of(K_MODEL));
    }

    /** @brief Returns the lr_scale of each group of @p assignment, in group order. */
    std::vector<double> scales_of(const GroupAssignment& assignment)
    {
        std::vector<double> scales;
        for (const SushiAI::Optim::ParameterGroup& group : assignment.groups)
            scales.push_back(group.lr_scale);
        return scales;
    }

    /** @brief Names a parameter name and the block index it states after "layers.". */
    struct IndexRow
    {
        const char* name;                 /**< Names the row in the test's name. */
        const char* subject;              /**< Holds the parameter name. */
        std::optional<std::size_t> index; /**< Holds the index, or nothing. */
    };

    /** @brief Runs one parameter name per row. */
    class Small_BlockIndex : public testing::TestWithParam<IndexRow> {};

    /** @brief Names a 'parameter_groups' object the factory refuses and what its message names. */
    struct RefusedRow
    {
        const char* name;    /**< Names the row in the test's name. */
        const char* text;    /**< Holds the object as JSON. */
        const char* where;   /**< Holds what the message must name. */
        const char* problem; /**< Holds what the message must say of it. */
    };

    /** @brief Runs one refused object per row. */
    class Small_LayerDecaySectionRefusal : public testing::TestWithParam<RefusedRow> {};
} // namespace

/** @brief Tests that the name of the row states the block index of the row, or none. */
TEST_P(Small_BlockIndex, TheIndexFollowsThePrefix)
{
    EXPECT_EQ(block_index_of(GetParam().subject, "layers."), GetParam().index);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_BlockIndex,
    testing::Values(
        IndexRow{"AnIndexBeforeADot", "layers.3.weight", 3},
        IndexRow{"AnIndexOfSeveralDigits", "layers.12.attention.query.weight", 12},
        IndexRow{"AnIndexThatEndsTheName", "layers.7", 7},
        IndexRow{"AnotherPrefix", "head.3.weight", std::nullopt},
        IndexRow{"NoDigitAfterThePrefix", "layers.norm.weight", std::nullopt},
        IndexRow{"ALetterAfterTheDigits", "layers.3a.weight", std::nullopt},
        IndexRow{"ThePrefixAlone", "layers.", std::nullopt},
        IndexRow{"TenDigits", "layers.1234567890.weight", std::nullopt}),
    [](const testing::TestParamInfo<IndexRow>& info) { return std::string(info.param.name); });

/** @brief Tests that block l of L takes the scale decay^(L - l) and the rest the scale 1. */
TEST(Small_LayerDecayAssigner, ABlockTakesTheDecayOfItsDepth)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assign_model(half_decay()));

    ASSERT_EQ(assignment.groups.size(), 4u);
    EXPECT_EQ(assignment.groups[1].lr_scale, 0.25);
    EXPECT_EQ(assignment.groups[2].lr_scale, 0.5);
    EXPECT_EQ(assignment.groups[3].lr_scale, 1.0);
}

/** @brief Tests that a parameter is in the group of its block and the rest in the last group. */
TEST(Small_LayerDecayAssigner, AParameterIsInTheGroupOfItsBlock)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assign_model(half_decay()));

    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{3, 1, 2, 2, 3}));
}

/** @brief Tests that a stem pattern puts its parameters in group 0 at decay^(L + 1). */
TEST(Small_LayerDecayAssigner, TheStemTakesOneMoreDecayThanTheFirstBlock)
{
    LayerDecayOptions options = half_decay();
    options.stem = {"embed.*"};

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assign_model(options));

    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{0, 1, 2, 2, 3}));
    EXPECT_EQ(assignment.groups[0].lr_scale, 0.125);
}

/** @brief Tests that a stated count of blocks sets L, whatever the largest index is. */
TEST(Small_LayerDecayAssigner, AStatedCountOfBlocksSetsTheDepth)
{
    LayerDecayOptions options = half_decay();
    options.layers = 4;

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assign_model(options));

    ASSERT_EQ(assignment.groups.size(), 6u);
    EXPECT_EQ(assignment.groups[1].lr_scale, 0.0625);
    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{5, 1, 2, 2, 5}));
}

/** @brief Tests that a decay of 1 leaves the scale of every group at 1. */
TEST(Small_LayerDecayAssigner, ADecayOfOneLeavesEveryRate)
{
    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assign_model(LayerDecayOptions()));

    EXPECT_EQ(scales_of(assignment), std::vector<double>(4, 1.0));
}

/** @brief Tests that another prefix reads the blocks from the names that carry it. */
TEST(Small_LayerDecayAssigner, AnotherPrefixReadsItsOwnBlocks)
{
    LayerDecayOptions options = half_decay();
    options.prefix = "encoder.blocks.";
    const std::vector<ParameterBinding> model{named_binding("encoder.blocks.0.weight"),
                                              named_binding("layers.5.weight")};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<LayerDecayAssigner> assigner,
                            LayerDecayAssigner::make(options));

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment, assigner->assign(span_of(model)));

    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{1, 2}));
}

/** @brief Tests that a model in which no name states a block is refused with the prefix. */
TEST(Small_LayerDecayAssigner, AModelWithoutABlockIsRefused)
{
    LayerDecayOptions options = half_decay();
    options.prefix = "blocks.";

    SA_EXPECT_FAILURE(assign_model(options), StatusCode::InvalidDescription, "no block",
                      "'blocks.'");
}

/** @brief Tests that a block past the stated count is refused with both numbers. */
TEST(Small_LayerDecayAssigner, ABlockPastTheStatedCountIsRefused)
{
    LayerDecayOptions options = half_decay();
    options.layers = 1;

    SA_EXPECT_FAILURE(assign_model(options), StatusCode::InvalidDescription, "block 1",
                      "1 block(s)");
}

/** @brief Tests that a stem pattern no name matches is refused with the pattern. */
TEST(Small_LayerDecayAssigner, AStemPatternNoNameMatchesIsRefused)
{
    LayerDecayOptions options = half_decay();
    options.stem = {"patch_embed.*"};

    SA_EXPECT_FAILURE(assign_model(options), StatusCode::InvalidDescription, "stem",
                      "'patch_embed.*'");
}

/** @brief Tests that the check refuses a decay of zero, above one and that is no number. */
TEST(Small_LayerDecayOptions, ADecayOutsideTheUnitIntervalIsRefused)
{
    LayerDecayOptions zero;
    zero.decay = 0.0;
    LayerDecayOptions above;
    above.decay = 1.5;
    LayerDecayOptions nan;
    nan.decay = std::numeric_limits<double>::quiet_NaN();

    SA_EXPECT_FAILURE(check_layer_decay_options(zero), StatusCode::InvalidDescription, "(0, 1]");
    SA_EXPECT_FAILURE(check_layer_decay_options(above), StatusCode::InvalidDescription, "1.5");
    SA_EXPECT_FAILURE(check_layer_decay_options(nan), StatusCode::InvalidDescription, "(0, 1]");
}

/** @brief Tests that the check refuses an empty prefix and an empty stem pattern. */
TEST(Small_LayerDecayOptions, AnEmptyPrefixOrStemPatternIsRefused)
{
    LayerDecayOptions no_prefix;
    no_prefix.prefix.clear();
    LayerDecayOptions empty_stem;
    empty_stem.stem = {""};

    SA_EXPECT_FAILURE(check_layer_decay_options(no_prefix), StatusCode::InvalidDescription,
                      "empty prefix");
    SA_EXPECT_FAILURE(check_layer_decay_options(empty_stem), StatusCode::InvalidDescription,
                      "stem pattern", "empty");
}

/** @brief Tests that an object states every option of the assigner it builds. */
TEST(Small_LayerDecaySection, AnObjectIsReadIntoItsOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<ParameterGroupAssigner> assigner,
        make_layer_decay_assigner(
            groups_section(R"({"type": "llrd", "decay": 0.5, "prefix": "layers.", "layers": 4,
                               "stem": ["embed.*"]})"),
            "parameter_groups"));

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assigner->assign(span_of(K_MODEL)));
    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{0, 1, 2, 2, 5}));
    EXPECT_EQ(assignment.groups[0].lr_scale, 0.03125);
}

/** @brief Tests that an object with the decay alone reads the blocks under "layers.". */
TEST(Small_LayerDecaySection, TheDecayAloneReadsTheDefaultPrefix)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<ParameterGroupAssigner> assigner,
        make_layer_decay_assigner(groups_section(R"({"type": "llrd", "decay": 0.5})"),
                                  "parameter_groups"));

    SA_ASSERT_OK_AND_ASSIGN(const GroupAssignment assignment,
                            assigner->assign(span_of(K_MODEL)));
    EXPECT_EQ(assignment.group_of, (std::vector<std::uint32_t>{3, 1, 2, 2, 3}));
}

/** @brief Tests that the factory refuses the object of its row and names the member. */
TEST_P(Small_LayerDecaySectionRefusal, TheObjectIsRefused)
{
    const RefusedRow& row = GetParam();

    SA_EXPECT_FAILURE(make_layer_decay_assigner(groups_section(row.text), "parameter_groups"),
                      StatusCode::InvalidDescription, row.where, row.problem);
}

INSTANTIATE_TEST_SUITE_P(
    Objects, Small_LayerDecaySectionRefusal,
    testing::Values(
        RefusedRow{"AValueThatIsNoObject", R"([0.5])", "parameter_groups", "must be an object"},
        RefusedRow{"NoDecay", R"({"type": "llrd"})", "parameter_groups", "'decay'"},
        RefusedRow{"ADecayThatIsNoNumber", R"({"decay": "half"})", "parameter_groups 'decay'",
                   "a number"},
        RefusedRow{"ADecayAboveOne", R"({"decay": 2})", "parameter_groups", "(0, 1]"},
        RefusedRow{"APrefixThatIsNoString", R"({"decay": 0.5, "prefix": 3})",
                   "parameter_groups 'prefix'", "a string"},
        RefusedRow{"ACountOfZeroBlocks", R"({"decay": 0.5, "layers": 0})",
                   "parameter_groups 'layers'", "positive"},
        RefusedRow{"AStemThatIsNoArray", R"({"decay": 0.5, "stem": "embed.*"})",
                   "parameter_groups 'stem'", "an array"},
        RefusedRow{"AStemEntryThatIsNoString", R"({"decay": 0.5, "stem": [3]})",
                   "parameter_groups 'stem' entry 0", "a string"},
        RefusedRow{"AnEmptyStemEntry", R"({"decay": 0.5, "stem": [""]})",
                   "parameter_groups 'stem' entry 0", "empty"},
        RefusedRow{"AnUnknownKey", R"({"decay": 0.5, "depth": 12})", "parameter_groups",
                   "'depth'"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return std::string(info.param.name); });
