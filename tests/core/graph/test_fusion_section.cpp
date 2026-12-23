/**************************************************************************/
/* test_fusion_section.cpp                                                */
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
 * @file test_fusion_section.cpp
 * @brief Tests the reader of the "fusion" value of a training file and the options it makes.
 * @author Mustafa Garip
 */

#include <string>
#include <string_view>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/graph/fusion_section.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Config::Value;
    using SushiAI::Graph::FusedForm;
    using SushiAI::Graph::FusionOptions;
    using SushiAI::Graph::FusionSection;
    using SushiAI::Graph::read_fusion_section;
    using SushiAI::Test::require_value;

    /** @brief Parses @p text as the "fusion" value of a training file. */
    Value section_from(std::string_view text)
    {
        return require_value(SushiAI::Config::parse_json(text, "<test>"));
    }

    /** @brief Names a value the reader refuses and what the refusal says. */
    struct RefusedRow
    {
        const char* name;   /**< Names the row in the test's name. */
        const char* text;   /**< Holds the JSON of the value. */
        const char* needle; /**< Holds what the message must name. */
    };

    /** @brief Runs one refused value per row. */
    class Small_FusionSectionRefusal : public testing::TestWithParam<RefusedRow> {};
} // namespace

/** @brief Tests that a file with no "fusion" fuses and disables no form. */
TEST(Small_FusionSection, ANullValueFusesEveryForm)
{
    SA_ASSERT_OK_AND_ASSIGN(const FusionSection read, read_fusion_section(Value()));

    EXPECT_TRUE(read.enabled);
    EXPECT_TRUE(read.disabled.empty());
}

/** @brief Tests that the boolean false turns the pass off. */
TEST(Small_FusionSection, FalseTurnsThePassOff)
{
    SA_ASSERT_OK_AND_ASSIGN(const FusionSection read,
                            read_fusion_section(section_from("false")));

    EXPECT_FALSE(read.enabled);
}

/** @brief Tests that an object states "enabled" and lists its disabled forms in file order. */
TEST(Small_FusionSection, AnObjectListsItsDisabledFormsInFileOrder)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const FusionSection read,
        read_fusion_section(section_from(
            R"({"enabled": true, "disabled": ["exp-sub-scale", "gemm+bias+relu"]})")));

    EXPECT_TRUE(read.enabled);
    ASSERT_EQ(read.disabled.size(), 2u);
    EXPECT_EQ(read.disabled[0], FusedForm::ExpSubScale);
    EXPECT_EQ(read.disabled[1], FusedForm::GEMMBiasReLU);
}

/** @brief Tests that an object without "enabled" fuses. */
TEST(Small_FusionSection, AnObjectWithoutEnabledFuses)
{
    SA_ASSERT_OK_AND_ASSIGN(const FusionSection read,
                            read_fusion_section(section_from(R"({"disabled": []})")));

    EXPECT_TRUE(read.enabled);
    EXPECT_TRUE(read.disabled.empty());
}

/** @brief Tests that the options view the section's switch and its disabled forms. */
TEST(Small_FusionSection, TheOptionsCarryTheSwitchAndTheDisabledForms)
{
    FusionSection section;
    section.enabled = false;
    section.disabled = {FusedForm::GEMMBias, FusedForm::GEMMBiasTanh};

    const FusionOptions options = section.options();

    EXPECT_FALSE(options.enabled);
    ASSERT_EQ(options.disabled.size(), 2u);
    EXPECT_EQ(options.disabled[0], FusedForm::GEMMBias);
    EXPECT_EQ(options.disabled[1], FusedForm::GEMMBiasTanh);
    EXPECT_TRUE(options.observed.empty());
}

/** @brief Tests that the reader refuses the value of its row and names what is wrong. */
TEST_P(Small_FusionSectionRefusal, TheValueIsRefused)
{
    const RefusedRow& row = GetParam();

    SA_EXPECT_FAILURE(read_fusion_section(section_from(row.text)),
                      StatusCode::InvalidDescription, "fusion", row.needle);
}

INSTANTIATE_TEST_SUITE_P(
    Values, Small_FusionSectionRefusal,
    testing::Values(
        RefusedRow{"AString", R"("off")", "must be a boolean or an object"},
        RefusedRow{"AnUnknownKey", R"({"forms": []})", "does not accept 'forms'"},
        RefusedRow{"EnabledThatIsNoBoolean", R"({"enabled": 1})", "fusion 'enabled'"},
        RefusedRow{"DisabledThatIsNoArray", R"({"disabled": "gemm+bias"})",
                   "fusion 'disabled'"},
        RefusedRow{"AnEntryThatIsNoString", R"({"disabled": [3]})",
                   "fusion 'disabled' entry 0"},
        RefusedRow{"AnEntryThatIsNoForm", R"({"disabled": ["gemm+bias", "conv+bn"]})",
                   "entry 1 is 'conv+bn', which is no fused form"},
        RefusedRow{"TheNameOfNoForm", R"({"disabled": ["none"]})",
                   "'none', which is no fused form"},
        RefusedRow{"AFormNamedTwice", R"({"disabled": ["gemm+bias", "gemm+bias"]})",
                   "entry 1 names 'gemm+bias' a second time"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return std::string(info.param.name); });
