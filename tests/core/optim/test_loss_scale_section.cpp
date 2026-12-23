/**************************************************************************/
/* test_loss_scale_section.cpp                                            */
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
 * @file test_loss_scale_section.cpp
 * @brief Tests the reader of the "loss_scaling" member of a training file's precision.
 * @author Mustafa Garip
 */

#include <optional>
#include <string>
#include <string_view>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/loss_scale_section.hpp>
#include <SushiAI/optim/loss_scaler.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Config::Value;
    using SushiAI::Optim::LossScaleOptions;
    using SushiAI::Optim::read_loss_scaling;
    using SushiAI::Test::require_value;

    /** @brief Parses @p text as the "loss_scaling" member of a training file's precision. */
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
    class Small_LossScaleSectionRefusal : public testing::TestWithParam<RefusedRow> {};
} // namespace

/** @brief Tests that a run that narrows scales its loss when the file states nothing. */
TEST(Small_LossScaleSection, ANullValueScalesTheLossOfARunThatNarrows)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::optional<LossScaleOptions> read,
                            read_loss_scaling(Value(), true));

    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(read->initial, 65536.0);
    EXPECT_EQ(read->growth_interval, 2000u);
}

/** @brief Tests that a run that narrows nothing scales no loss when the file states nothing. */
TEST(Small_LossScaleSection, ANullValueScalesNoLossOfARunThatNarrowsNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::optional<LossScaleOptions> read,
                            read_loss_scaling(Value(), false));

    EXPECT_FALSE(read.has_value());
}

/** @brief Tests that false turns the scaling of a run that narrows off. */
TEST(Small_LossScaleSection, FalseScalesNoLossOfARunThatNarrows)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::optional<LossScaleOptions> read,
                            read_loss_scaling(section_from("false"), true));

    EXPECT_FALSE(read.has_value());
}

/** @brief Tests that true scales the loss of a run that narrows nothing. */
TEST(Small_LossScaleSection, TrueScalesTheLossOfARunThatNarrowsNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::optional<LossScaleOptions> read,
                            read_loss_scaling(section_from("true"), false));

    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(read->initial, 65536.0);
}

/** @brief Tests that an object fills every option from the key of its name. */
TEST(Small_LossScaleSection, AnObjectFillsEveryOption)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::optional<LossScaleOptions> read,
        read_loss_scaling(section_from(R"({"initial": 1024, "growth": 4, "backoff": 0.25,
                                            "growth_interval": 50, "minimum": 2,
                                            "maximum": 4096})"),
                          false));

    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(read->initial, 1024.0);
    EXPECT_EQ(read->growth, 4.0);
    EXPECT_EQ(read->backoff, 0.25);
    EXPECT_EQ(read->growth_interval, 50u);
    EXPECT_EQ(read->minimum, 2.0);
    EXPECT_EQ(read->maximum, 4096.0);
}

/** @brief Tests that an object leaves the options it does not state at their defaults. */
TEST(Small_LossScaleSection, AnObjectKeepsTheDefaultsItDoesNotState)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::optional<LossScaleOptions> read,
                            read_loss_scaling(section_from(R"({"initial": 256})"), true));

    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(read->initial, 256.0);
    EXPECT_EQ(read->growth, 2.0);
    EXPECT_EQ(read->backoff, 0.5);
    EXPECT_EQ(read->growth_interval, 2000u);
    EXPECT_EQ(read->minimum, 1.0);
    EXPECT_EQ(read->maximum, 1073741824.0);
}

/** @brief Tests that the reader refuses the value of its row and names what is wrong. */
TEST_P(Small_LossScaleSectionRefusal, TheValueIsRefused)
{
    const RefusedRow& row = GetParam();

    SA_EXPECT_FAILURE(read_loss_scaling(section_from(row.text), true),
                      StatusCode::InvalidDescription, "precision 'loss_scaling'", row.needle);
}

INSTANTIATE_TEST_SUITE_P(
    Values, Small_LossScaleSectionRefusal,
    testing::Values(
        RefusedRow{"AString", R"("dynamic")", "must be a boolean or an object"},
        RefusedRow{"AnUnknownKey", R"({"scale": 8})", "does not accept 'scale'"},
        RefusedRow{"AnInitialThatIsNoNumber", R"({"initial": "high"})",
                   "'initial' must be a number"},
        RefusedRow{"AFractionalInterval", R"({"growth_interval": 2.5})",
                   "'growth_interval' must be a whole number"},
        RefusedRow{"AZeroInterval", R"({"growth_interval": 0})",
                   "'growth_interval' must be positive, but it is 0"},
        RefusedRow{"ANegativeInterval", R"({"growth_interval": -3})",
                   "'growth_interval' must be positive, but it is -3"},
        RefusedRow{"AnInitialThatIsNoPowerOfTwo", R"({"initial": 1000})",
                   "must be a power of two"},
        RefusedRow{"AFloorAboveTheCeiling", R"({"minimum": 64, "maximum": 8, "initial": 64})",
                   "above its ceiling"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return std::string(info.param.name); });
