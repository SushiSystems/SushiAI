/**************************************************************************/
/* test_warmup_section.cpp                                                */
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
 * @file test_warmup_section.cpp
 * @brief Tests the reader of the "warmup" value and the ramp it puts on each group.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/train/warmup_section.hpp>

using namespace SushiAI;

namespace
{
    /** @brief Parses @p text and reads it as the "warmup" value. */
    Result<std::optional<Train::WarmupOptions>> read_text(std::string_view text)
    {
        SA_TRY_ASSIGN(const Config::Value value, Config::parse_json(std::string(text), "<test>"));
        return Train::read_warmup_section(value);
    }

    /** @brief Names a "warmup" value the reader refuses and what its message names. */
    struct RefusedRow
    {
        const char* name;   /**< Names the row in the test's name. */
        const char* text;   /**< Holds the value as JSON. */
        const char* needle; /**< Holds what the message must name. */
    };

    /** @brief Runs one refused value per row. */
    class Small_WarmupSectionRefusal : public testing::TestWithParam<RefusedRow> {};
} // namespace

/** @brief Tests that a file without the value states no warmup. */
TEST(Small_WarmupSection, ANullSectionStatesNoWarmup)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::optional<Train::WarmupOptions> read,
                            Train::read_warmup_section(Config::Value()));

    EXPECT_FALSE(read.has_value());
}

/** @brief Tests that the three members are read into the options. */
TEST(Small_WarmupSection, TheMembersAreReadIntoTheOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::optional<Train::WarmupOptions> read,
        read_text(R"({"epochs": 3, "min_updates": 100, "momentum": 0.8})"));

    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(read->epochs, 3.0);
    EXPECT_EQ(read->min_updates, 100);
    EXPECT_EQ(read->momentum, 0.8);
}

/** @brief Tests that the reader refuses the value of its row and names what is wrong. */
TEST_P(Small_WarmupSectionRefusal, TheValueIsRefused)
{
    const RefusedRow& row = GetParam();

    SA_EXPECT_FAILURE(read_text(row.text), StatusCode::InvalidDescription, row.needle);
}

INSTANTIATE_TEST_SUITE_P(
    Sections, Small_WarmupSectionRefusal,
    testing::Values(RefusedRow{"AnArray", "[]", "warmup"},
                    RefusedRow{"AnUnknownKey", R"({"epochs": 1, "steps": 2})", "steps"},
                    RefusedRow{"AMomentumOfOne", R"({"epochs": 1, "momentum": 1})", "momentum"},
                    RefusedRow{"ANegativeLength", R"({"epochs": -1})", "negative"},
                    RefusedRow{"ALengthOfNothing", R"({"momentum": 0.5})", "ramps over nothing"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return std::string(info.param.name); });

/** @brief Tests that the warmup lasts its epochs in updates, and at least min_updates. */
TEST(Small_WarmupSection, AWarmupLastsItsEpochsAndAtLeastItsLeastUpdates)
{
    const Train::WarmupOptions three{3.0, 0, std::nullopt};
    const Train::WarmupOptions floored{3.0, 100, std::nullopt};
    const Train::WarmupOptions quarter{0.25, 0, std::nullopt};

    EXPECT_EQ(Train::warmup_updates(three, 10), 30u);
    EXPECT_EQ(Train::warmup_updates(floored, 10), 100u);
    EXPECT_EQ(Train::warmup_updates(quarter, 10), 3u);
}

/** @brief Tests that every group ramps from the first update of the run. */
TEST(Small_WarmupSection, EveryGroupRampsFromTheFirstUpdate)
{
    std::vector<Optim::ParameterGroup> groups(2);
    groups[1].warmup_initial_lr = 0.1;

    SA_EXPECT_OK(Train::apply_warmup(Train::WarmupOptions{2.0, 0, 0.8}, 10, groups));

    EXPECT_EQ(groups[0].warmup_steps, 20u);
    EXPECT_EQ(groups[0].warmup_from_step, 0u);
    EXPECT_EQ(groups[0].warmup_momentum, 0.8);
    EXPECT_EQ(groups[1].warmup_steps, 20u);
    EXPECT_EQ(groups[1].warmup_initial_lr, 0.1);
}

/** @brief Tests that a start rate with no warmup to leave it is refused. */
TEST(Small_WarmupSection, AStartRateWithoutAWarmupIsRefused)
{
    std::vector<Optim::ParameterGroup> groups(2);
    groups[1].warmup_initial_lr = 0.1;

    SA_EXPECT_FAILURE(Train::apply_warmup(std::nullopt, 10, groups),
                      StatusCode::InvalidDescription, "group 1", "warmup_initial_lr");
}
