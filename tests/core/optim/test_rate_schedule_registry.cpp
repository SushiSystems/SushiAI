/**************************************************************************/
/* test_rate_schedule_registry.cpp                                        */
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
 * @file test_rate_schedule_registry.cpp
 * @brief Tests that the registry has one row a type and that each row reads its own section.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/rate_schedule.hpp>
#include <SushiAI/optim/rate_schedule_registry.hpp>
#include <SushiAI/optim/rate_schedule_section.hpp>

namespace
{
    using SushiAI::Test::require_value;
    using SushiAI::StatusCode;
    using SushiAI::Config::Value;
    using SushiAI::Optim::K_DEFAULT_SCHEDULE_TYPE;
    using SushiAI::Optim::K_SCHEDULE_REGISTRY;
    using SushiAI::Optim::RateSchedule;
    using SushiAI::Optim::read_rate_schedule_section;
    using SushiAI::Optim::ScheduleEntry;

    /** @brief Names the schedule a reader returns. */
    using Held = std::unique_ptr<RateSchedule>;

    /** @brief Holds a type, a section of it and the rate that section gives one update. */
    struct TypeRow
    {
        std::string_view type;    /**< The "type" the section states. */
        std::string_view section; /**< A section the reader of the type accepts. */
        std::int64_t iteration;   /**< The update the rate is asked for. */
        double rate;              /**< The rate of that update, exact in binary. */
    };

    /** @brief Lists one section of every type a training file may name. */
    const TypeRow K_ROWS[] = {
        // One step at update 3 halves the base rate of 0.5.
        {"step", R"({"type": "step", "base_rate": 0.5, "steps": [3], "scales": [0.5]})", 3, 0.25},
        // The first of two warm-up updates has half the base rate.
        {"cosine",
         R"({"type": "cosine", "base_rate": 0.5, "warmup_iterations": 2,
             "total_iterations": 10, "final_rate": 0.25})",
         1, 0.25},
        // Update 14 is past the 2 warm-up, 4 stable and 8 decay updates.
        {"wsd",
         R"({"type": "wsd", "base_rate": 0.5, "warmup_iterations": 2, "stable_iterations": 4,
             "decay_iterations": 8, "final_rate": 0.25})",
         14, 0.25},
        // The cycle ends at the base rate over the final_div_factor of 4.
        {"one_cycle",
         R"({"type": "one_cycle", "base_rate": 0.5, "total_iterations": 16, "pct_start": 0.25,
             "div_factor": 2.0, "final_div_factor": 4.0})",
         16, 0.125},
        // Update 4 starts the second cycle of four at the base rate.
        {"cosine_restarts",
         R"({"type": "cosine_restarts", "base_rate": 0.5, "first_cycle_iterations": 4})", 4, 0.5},
        // Update 6 is half way from the warm-up end at 2 to the decay end at 10.
        {"linear",
         R"({"type": "linear", "base_rate": 0.5, "warmup_iterations": 2,
             "total_iterations": 10, "final_rate": 0.25})",
         6, 0.375},
        // Four times the 4 warm-up updates halve the base rate.
        {"inverse_sqrt", R"({"type": "inverse_sqrt", "base_rate": 0.5, "warmup_iterations": 4})",
         16, 0.25},
    };

    /** @brief Parses @p text as a section of a training file. */
    Value section_from(std::string_view text)
    {
        return require_value(SushiAI::Config::parse_json(text, "<test>"));
    }

    /** @brief Returns the row of the registry whose type is @p type, null when it has none. */
    const ScheduleEntry* find_entry(std::string_view type)
    {
        const ScheduleEntry* found = nullptr;
        for (const ScheduleEntry& entry : K_SCHEDULE_REGISTRY)
        {
            if (entry.type == type)
                found = &entry;
        }
        return found;
    }

    /** @brief Runs one case per type of K_ROWS. */
    class Small_RateScheduleRegistryTypes : public ::testing::TestWithParam<TypeRow>
    {

    };
} // namespace

/** @brief Tests that the registry lists the seven types, each once, step first. */
TEST(Small_RateScheduleRegistry, TheRegistryNamesEachTypeOnce)
{
    std::vector<std::string_view> types;
    for (const ScheduleEntry& entry : K_SCHEDULE_REGISTRY)
        types.push_back(entry.type);

    const std::vector<std::string_view> expected = {
        "step", "cosine", "wsd", "one_cycle", "cosine_restarts", "linear", "inverse_sqrt"};
    EXPECT_EQ(types, expected);
}

/** @brief Tests that a section without a type is read as a step schedule. */
TEST(Small_RateScheduleRegistry, TheDefaultTypeIsStep)
{
    EXPECT_EQ(K_DEFAULT_SCHEDULE_TYPE, "step");
}

/** @brief Tests that the factory of a row reads a section of its type as that schedule. */
TEST_P(Small_RateScheduleRegistryTypes, TheFactoryOfARowReadsASectionOfItsType)
{
    const TypeRow& row = GetParam();
    const ScheduleEntry* const entry = find_entry(row.type);
    ASSERT_NE(entry, nullptr);

    SA_ASSERT_OK_AND_ASSIGN(const Held held, entry->make(section_from(row.section)));

    ASSERT_NE(held, nullptr);
    EXPECT_EQ(held->type_name(), row.type);
    EXPECT_EQ(held->base_rate(), 0.5);
    EXPECT_EQ(held->rate_at(row.iteration), row.rate);
}

/** @brief Tests that the reader of any type finds the row by the type a section states. */
TEST_P(Small_RateScheduleRegistryTypes, ASectionIsReadByTheRowOfItsType)
{
    const TypeRow& row = GetParam();

    SA_ASSERT_OK_AND_ASSIGN(const Held held,
                            read_rate_schedule_section(section_from(row.section)));

    ASSERT_NE(held, nullptr);
    EXPECT_EQ(held->type_name(), row.type);
    EXPECT_EQ(held->rate_at(row.iteration), row.rate);
}

/** @brief Tests that the section a schedule writes reads back as the same curve. */
TEST_P(Small_RateScheduleRegistryTypes, AWrittenSectionReadsBackAsTheSameCurve)
{
    const TypeRow& row = GetParam();

    SA_ASSERT_OK_AND_ASSIGN(const Held held,
                            read_rate_schedule_section(section_from(row.section)));
    SA_ASSERT_OK_AND_ASSIGN(const Value written, held->to_config());
    SA_ASSERT_OK_AND_ASSIGN(const Held read, read_rate_schedule_section(written));

    EXPECT_EQ(require_value(require_value(written.at("type", "section")).as_string("type")),
              row.type);
    EXPECT_EQ(read->type_name(), row.type);
    EXPECT_EQ(read->rate_at(row.iteration), row.rate);
    EXPECT_EQ(read->describe(), held->describe());
}

/** @brief Tests that a factory refuses a section that states the type of another row. */
TEST_P(Small_RateScheduleRegistryTypes, AFactoryRefusesASectionOfAnotherType)
{
    const TypeRow& row = GetParam();
    const ScheduleEntry* const entry = find_entry(row.type);
    ASSERT_NE(entry, nullptr);

    SA_EXPECT_FAILURE(entry->make(section_from(R"({"type": "staircase"})")),
                      StatusCode::InvalidDescription, "schedule 'type' is 'staircase'");
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_RateScheduleRegistryTypes, ::testing::ValuesIn(K_ROWS));
