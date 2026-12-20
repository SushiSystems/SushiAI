/**************************************************************************/
/* test_rematerialise_section.cpp                                         */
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
 * @file test_rematerialise_section.cpp
 * @brief Tests the reader of the "rematerialise" value of a training file.
 * @author Mustafa Garip
 */

#include <string>
#include <string_view>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/rematerialise_section.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Config::Value;
    using SushiAI::Graph::read_rematerialise_section;
    using SushiAI::Test::require_value;

    /** @brief Parses @p text as the "rematerialise" value of a training file. */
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
    class Small_RematerialiseSectionRefusal : public testing::TestWithParam<RefusedRow> {};
} // namespace

/** @brief Tests that a file with no "rematerialise" recomputes stored im2col results. */
TEST(Small_RematerialiseSection, ANullValueRecomputesIm2col)
{
    SA_ASSERT_OK_AND_ASSIGN(const bool recomputes, read_rematerialise_section(Value()));

    EXPECT_TRUE(recomputes);
}

/** @brief Tests that "im2col" recomputes stored im2col results. */
TEST(Small_RematerialiseSection, Im2colRecomputes)
{
    SA_ASSERT_OK_AND_ASSIGN(const bool recomputes,
                            read_rematerialise_section(section_from(R"("im2col")")));

    EXPECT_TRUE(recomputes);
}

/** @brief Tests that "off" recomputes nothing. */
TEST(Small_RematerialiseSection, OffRecomputesNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(const bool recomputes,
                            read_rematerialise_section(section_from(R"("off")")));

    EXPECT_FALSE(recomputes);
}

/** @brief Tests that the reader refuses the value of its row and names what is wrong. */
TEST_P(Small_RematerialiseSectionRefusal, TheValueIsRefused)
{
    const RefusedRow& row = GetParam();

    SA_EXPECT_FAILURE(read_rematerialise_section(section_from(row.text)),
                      StatusCode::InvalidDescription, "rematerialise", row.needle);
}

INSTANTIATE_TEST_SUITE_P(
    Values, Small_RematerialiseSectionRefusal,
    testing::Values(
        RefusedRow{"ABoolean", "false", "rematerialise"},
        RefusedRow{"Checkpoint", R"("checkpoint")", "'checkpoint'; it names \"im2col\" or \"off\""},
        RefusedRow{"AnObject", R"({"mode": "off"})", "rematerialise"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return std::string(info.param.name); });
