/**************************************************************************/
/* test_weight_ema_section.cpp                                            */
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
 * @file test_weight_ema_section.cpp
 * @brief Tests the reader of the "ema" value of a training file.
 * @author Mustafa Garip
 * @see tests/core/optim/test_weight_ema_section.md
 */

#include <optional>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/weight_ema.hpp>
#include <SushiAI/optim/weight_ema_section.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Config::Value;
    using SushiAI::Optim::EMAOptions;
    using SushiAI::Optim::read_ema_section;
    using SushiAI::Test::require_value;

    /** @brief Parses @p text as the "ema" value of a training file. */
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
    class Small_WeightEMASectionRefusal : public testing::TestWithParam<RefusedRow>
    {
    };
} // namespace

/** @brief Tests that a file without the key keeps no weight average. */
TEST(Small_WeightEMASection, ANullValueKeepsNoAverage)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::optional<EMAOptions> read, read_ema_section(Value()));

    EXPECT_FALSE(read.has_value());
}

/** @brief Tests that an object of no key keeps an average of the default options. */
TEST(Small_WeightEMASection, AnEmptyObjectKeepsTheDefaultAverage)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::optional<EMAOptions> read,
                            read_ema_section(section_from("{}")));

    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(read->decay, 0.9999);
    EXPECT_EQ(read->warmup_tau, 2000.0);
    EXPECT_EQ(read->update_every, 1u);
    EXPECT_FALSE(read->swa_mode);
    EXPECT_EQ(read->swa_start_step, 0u);
}

/** @brief Tests that an object fills every option from the key of its name. */
TEST(Small_WeightEMASection, AnObjectFillsEveryOption)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::optional<EMAOptions> read,
        read_ema_section(section_from(R"({"decay": 0.5, "warmup_tau": 0, "update_every": 4,
                                          "swa_mode": true, "swa_start_step": 12})")));

    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(read->decay, 0.5);
    EXPECT_EQ(read->warmup_tau, 0.0);
    EXPECT_EQ(read->update_every, 4u);
    EXPECT_TRUE(read->swa_mode);
    EXPECT_EQ(read->swa_start_step, 12u);
}

/** @brief Tests that each row is refused with a message that names what is wrong. */
TEST_P(Small_WeightEMASectionRefusal, IsRefusedNamingTheMember)
{
    SA_EXPECT_FAILURE(read_ema_section(section_from(GetParam().text)),
                      StatusCode::InvalidDescription, GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Values, Small_WeightEMASectionRefusal,
    testing::Values(RefusedRow{"ANumber", "0.999", "ema"},
                    RefusedRow{"AnUnknownKey", R"({"eval_with_ema": true})", "eval_with_ema"},
                    RefusedRow{"ADecayAboveOne", R"({"decay": 2})", "'decay'"},
                    RefusedRow{"ADecayThatIsText", R"({"decay": "high"})", "decay"},
                    RefusedRow{"ANegativeCadence", R"({"update_every": -1})", "update_every"},
                    RefusedRow{"ACadenceOfZero", R"({"update_every": 0})", "'update_every'"},
                    RefusedRow{"AFractionalStart", R"({"swa_start_step": 1.5})",
                               "swa_start_step"},
                    RefusedRow{"AModeThatIsNoBoolean", R"({"swa_mode": 1})", "swa_mode"},
                    RefusedRow{"AFileOfItsOwn", R"({"checkpoint": "a.sushi"})", "checkpoint"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return info.param.name; });
