/**************************************************************************/
/* test_one_cycle_schedule_section.cpp                                    */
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
 * @file test_one_cycle_schedule_section.cpp
 * @brief Tests the section a OneCycleSchedule is written as and read from, and what both refuse.
 * @author Mustafa Garip
 */

#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <gtest/gtest.h>
#include <SushiAI/config/json_writer.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/one_cycle_schedule.hpp>
#include <SushiAI/optim/one_cycle_schedule_section.hpp>
#include <SushiAI/optim/rate_schedule.hpp>

namespace
{
    using SushiAI::Test::require_value;
    using SushiAI::StatusCode;
    using SushiAI::Config::Value;
    using SushiAI::Optim::K_ONE_CYCLE_SCHEDULE_TYPE;
    using SushiAI::Optim::make_one_cycle_schedule;
    using SushiAI::Optim::make_rate_schedule;
    using SushiAI::Optim::OneCycleSchedule;
    using SushiAI::Optim::RateSchedule;
    using SushiAI::Optim::read_one_cycle_schedule_section;
    using SushiAI::Optim::write_one_cycle_schedule_section;

    /** @brief Holds a section that states every key of a one-cycle schedule. */
    constexpr std::string_view K_SECTION = R"({
        "type": "one_cycle",
        "base_rate": 0.5,
        "total_iterations": 16,
        "pct_start": 0.25,
        "div_factor": 2.0,
        "final_div_factor": 4.0
    })";

    /** @brief Returns the schedule K_SECTION states. */
    OneCycleSchedule make_schedule()
    {
        OneCycleSchedule schedule;
        schedule.base_rate = 0.5;
        schedule.total_iterations = 16;
        schedule.pct_start = 0.25;
        schedule.div_factor = 2.0;
        schedule.final_div_factor = 4.0;
        return schedule;
    }

    /** @brief Parses @p text as a section of a training file. */
    Value section_from(std::string_view text)
    {
        return require_value(SushiAI::Config::parse_json(text, "<test>"));
    }
} // namespace

/** @brief Tests that the reader fills every field from the key of its name. */
TEST(Small_OneCycleScheduleSection, ReadsEveryFieldOfASection)
{
    SA_ASSERT_OK_AND_ASSIGN(const OneCycleSchedule read,
                            read_one_cycle_schedule_section(section_from(K_SECTION)));

    EXPECT_EQ(read.base_rate, 0.5);
    EXPECT_EQ(read.total_iterations, 16);
    EXPECT_EQ(read.pct_start, 0.25);
    EXPECT_EQ(read.div_factor, 2.0);
    EXPECT_EQ(read.final_div_factor, 4.0);
}

/** @brief Tests that the writer states the type and every key, each read back as written. */
TEST(Small_OneCycleScheduleSection, TheWriterStatesTheTypeAndEveryKey)
{
    SA_ASSERT_OK_AND_ASSIGN(const Value section,
                            write_one_cycle_schedule_section(make_schedule()));

    const auto read = [&section](const char* key) -> const Value&
    {
        return require_value(section.at(key, "section"));
    };

    EXPECT_EQ(require_value(read("type").as_string("type")), K_ONE_CYCLE_SCHEDULE_TYPE);
    EXPECT_EQ(require_value(read("base_rate").as_real("base_rate")), 0.5);
    EXPECT_EQ(require_value(read("total_iterations").as_int("total_iterations")), 16);
    EXPECT_EQ(require_value(read("pct_start").as_real("pct_start")), 0.25);
    EXPECT_EQ(require_value(read("div_factor").as_real("div_factor")), 2.0);
    EXPECT_EQ(require_value(read("final_div_factor").as_real("final_div_factor")), 4.0);
}

/** @brief Tests that a schedule survives the writer, JSON text, the parser and the reader. */
TEST(Small_OneCycleScheduleSection, ASectionRoundTripsEveryField)
{
    OneCycleSchedule schedule = make_schedule();
    schedule.base_rate = 0.0006;
    schedule.pct_start = 0.3;
    schedule.div_factor = 25.0;
    schedule.final_div_factor = 10000.0;

    SA_ASSERT_OK_AND_ASSIGN(const Value section, write_one_cycle_schedule_section(schedule));
    SA_ASSERT_OK_AND_ASSIGN(const std::string text, SushiAI::Config::write_json(section));
    SA_ASSERT_OK_AND_ASSIGN(const OneCycleSchedule read,
                            read_one_cycle_schedule_section(section_from(text)));

    EXPECT_EQ(read.base_rate, schedule.base_rate);
    EXPECT_EQ(read.total_iterations, schedule.total_iterations);
    EXPECT_EQ(read.pct_start, schedule.pct_start);
    EXPECT_EQ(read.div_factor, schedule.div_factor);
    EXPECT_EQ(read.final_div_factor, schedule.final_div_factor);
}

/** @brief Tests that a key left out keeps the default of its field. */
TEST(Small_OneCycleScheduleSection, AKeyLeftOutKeepsTheDefaultOfItsField)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const OneCycleSchedule read,
        read_one_cycle_schedule_section(
            section_from(R"({"base_rate": 0.5, "total_iterations": 16})")));

    EXPECT_EQ(read.pct_start, 0.3);
    EXPECT_EQ(read.div_factor, 25.0);
    EXPECT_EQ(read.final_div_factor, 10000.0);
}

/** @brief Tests each section the reader refuses, and that the refusal names the key. */
TEST(Small_OneCycleScheduleSection, TheReaderRefusesAndNamesTheKey)
{
    SA_EXPECT_FAILURE(read_one_cycle_schedule_section(section_from(R"({"type": "cosine"})")),
                      StatusCode::InvalidDescription, "schedule 'type'", "'cosine'",
                      "the one_cycle schedule states 'one_cycle'");
    SA_EXPECT_FAILURE(
        read_one_cycle_schedule_section(section_from(R"({"warmup_iterations": 3})")),
        StatusCode::InvalidDescription, "schedule does not accept 'warmup_iterations'",
        "'pct_start'");
    SA_EXPECT_FAILURE(
        read_one_cycle_schedule_section(section_from(R"({"total_iterations": 1.5})")),
        StatusCode::InvalidDescription, "schedule 'total_iterations'", "whole number");
    SA_EXPECT_FAILURE(
        read_one_cycle_schedule_section(
            section_from(R"({"total_iterations": 16, "pct_start": 1.5})")),
        StatusCode::InvalidDescription, "schedule: ", "pct_start of 1.5");
    SA_EXPECT_FAILURE(read_one_cycle_schedule_section(section_from(R"({"base_rate": 0.5})")),
                      StatusCode::InvalidDescription, "schedule: ", "cycle of 0 iterations");
    SA_EXPECT_FAILURE(read_one_cycle_schedule_section(section_from("[]")),
                      StatusCode::InvalidDescription, "schedule must be an object");
}

/** @brief Tests that the writer refuses a number JSON cannot hold and what the check refuses. */
TEST(Small_OneCycleScheduleSection, TheWriterRefusesWhatASectionCannotHold)
{
    OneCycleSchedule infinite = make_schedule();
    infinite.base_rate = std::numeric_limits<double>::infinity();
    SA_EXPECT_FAILURE(write_one_cycle_schedule_section(infinite),
                      StatusCode::InvalidDescription, "schedule 'base_rate'", "finite");

    OneCycleSchedule endless_fall = make_schedule();
    endless_fall.final_div_factor = std::numeric_limits<double>::infinity();
    SA_EXPECT_FAILURE(write_one_cycle_schedule_section(endless_fall),
                      StatusCode::InvalidDescription, "schedule 'final_div_factor'", "finite");

    OneCycleSchedule rising_start = make_schedule();
    rising_start.div_factor = 0.5;
    SA_EXPECT_FAILURE(write_one_cycle_schedule_section(rising_start),
                      StatusCode::InvalidDescription, "schedule: ", "div_factor of 0.5");
}

/** @brief Tests that a schedule held for a run gives the rates and the section of its curve. */
TEST(Small_OneCycleScheduleSection, AHeldScheduleGivesTheRatesAndTheSectionOfItsCurve)
{
    const OneCycleSchedule curve = make_schedule();

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RateSchedule> held, make_rate_schedule(curve));
    SA_ASSERT_OK_AND_ASSIGN(const Value section, held->to_config());
    SA_ASSERT_OK_AND_ASSIGN(const OneCycleSchedule read,
                            read_one_cycle_schedule_section(section));

    EXPECT_EQ(held->type_name(), "one_cycle");
    EXPECT_EQ(held->base_rate(), 0.5);
    EXPECT_EQ(held->rate_at(0), 0.25);
    EXPECT_EQ(held->rate_at(4), 0.5);
    EXPECT_EQ(held->rate_at(16), 0.125);
    EXPECT_EQ(held->describe(), curve.describe());
    EXPECT_EQ(read.total_iterations, 16);
    EXPECT_EQ(read.pct_start, 0.25);
}

/** @brief Tests that a section is read as the schedule of a run, and refused as the reader does. */
TEST(Small_OneCycleScheduleSection, ASectionIsReadAsTheScheduleOfARun)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RateSchedule> held,
                            make_one_cycle_schedule(section_from(K_SECTION)));

    EXPECT_EQ(held->type_name(), "one_cycle");
    EXPECT_EQ(held->rate_at(16), 0.125);
    SA_EXPECT_FAILURE(make_one_cycle_schedule(section_from(R"({"base_rate": 0.5})")),
                      StatusCode::InvalidDescription, "schedule: ", "cycle of 0 iterations");
}
