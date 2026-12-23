/**************************************************************************/
/* test_linear_schedule_section.cpp                                       */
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
 * @file test_linear_schedule_section.cpp
 * @brief Tests the section a LinearSchedule is written as and read from, and what both refuse.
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
#include <SushiAI/optim/linear_schedule.hpp>
#include <SushiAI/optim/linear_schedule_section.hpp>
#include <SushiAI/optim/rate_schedule.hpp>

namespace
{
    using SushiAI::Test::require_value;
    using SushiAI::StatusCode;
    using SushiAI::Config::Value;
    using SushiAI::Optim::K_LINEAR_SCHEDULE_TYPE;
    using SushiAI::Optim::LinearSchedule;
    using SushiAI::Optim::make_linear_schedule;
    using SushiAI::Optim::make_rate_schedule;
    using SushiAI::Optim::RateSchedule;
    using SushiAI::Optim::read_linear_schedule_section;
    using SushiAI::Optim::write_linear_schedule_section;

    /** @brief Holds a section that states every key of a linear schedule. */
    constexpr std::string_view K_SECTION = R"({
        "type": "linear",
        "base_rate": 0.5,
        "warmup_iterations": 2,
        "total_iterations": 10,
        "final_rate": 0.25
    })";

    /** @brief Returns the schedule K_SECTION states. */
    LinearSchedule make_schedule()
    {
        LinearSchedule schedule;
        schedule.base_rate = 0.5;
        schedule.warmup_iterations = 2;
        schedule.total_iterations = 10;
        schedule.final_rate = 0.25;
        return schedule;
    }

    /** @brief Parses @p text as a section of a training file. */
    Value section_from(std::string_view text)
    {
        return require_value(SushiAI::Config::parse_json(text, "<test>"));
    }
} // namespace

/** @brief Tests that the reader fills every field from the key of its name. */
TEST(Small_LinearScheduleSection, ReadsEveryFieldOfASection)
{
    SA_ASSERT_OK_AND_ASSIGN(const LinearSchedule read,
                            read_linear_schedule_section(section_from(K_SECTION)));

    EXPECT_EQ(read.base_rate, 0.5);
    EXPECT_EQ(read.warmup_iterations, 2);
    EXPECT_EQ(read.total_iterations, 10);
    EXPECT_EQ(read.final_rate, 0.25);
}

/** @brief Tests that the writer states the type and every key, each read back as written. */
TEST(Small_LinearScheduleSection, TheWriterStatesTheTypeAndEveryKey)
{
    SA_ASSERT_OK_AND_ASSIGN(const Value section, write_linear_schedule_section(make_schedule()));

    const auto read = [&section](const char* key) -> const Value&
    {
        return require_value(section.at(key, "section"));
    };

    EXPECT_EQ(require_value(read("type").as_string("type")), K_LINEAR_SCHEDULE_TYPE);
    EXPECT_EQ(require_value(read("base_rate").as_real("base_rate")), 0.5);
    EXPECT_EQ(require_value(read("warmup_iterations").as_int("warmup_iterations")), 2);
    EXPECT_EQ(require_value(read("total_iterations").as_int("total_iterations")), 10);
    EXPECT_EQ(require_value(read("final_rate").as_real("final_rate")), 0.25);
}

/** @brief Tests that a schedule survives the writer, JSON text, the parser and the reader. */
TEST(Small_LinearScheduleSection, ASectionRoundTripsEveryField)
{
    LinearSchedule schedule = make_schedule();
    schedule.base_rate = 0.0006;
    schedule.final_rate = 0.00006;

    SA_ASSERT_OK_AND_ASSIGN(const Value section, write_linear_schedule_section(schedule));
    SA_ASSERT_OK_AND_ASSIGN(const std::string text, SushiAI::Config::write_json(section));
    SA_ASSERT_OK_AND_ASSIGN(const LinearSchedule read,
                            read_linear_schedule_section(section_from(text)));

    EXPECT_EQ(read.base_rate, schedule.base_rate);
    EXPECT_EQ(read.warmup_iterations, schedule.warmup_iterations);
    EXPECT_EQ(read.total_iterations, schedule.total_iterations);
    EXPECT_EQ(read.final_rate, schedule.final_rate);
}

/** @brief Tests that a key left out keeps the default of its field. */
TEST(Small_LinearScheduleSection, AnEmptySectionReadsAsTheDefaults)
{
    SA_ASSERT_OK_AND_ASSIGN(const LinearSchedule read,
                            read_linear_schedule_section(section_from("{}")));

    EXPECT_EQ(read.base_rate, 0.0);
    EXPECT_EQ(read.warmup_iterations, 0);
    EXPECT_EQ(read.total_iterations, 0);
    EXPECT_EQ(read.final_rate, 0.0);
}

/** @brief Tests each section the reader refuses, and that the refusal names the key. */
TEST(Small_LinearScheduleSection, TheReaderRefusesAndNamesTheKey)
{
    SA_EXPECT_FAILURE(read_linear_schedule_section(section_from(R"({"type": "cosine"})")),
                      StatusCode::InvalidDescription, "schedule 'type'", "'cosine'",
                      "the linear schedule states 'linear'");
    SA_EXPECT_FAILURE(read_linear_schedule_section(section_from(R"({"steps": [1]})")),
                      StatusCode::InvalidDescription, "schedule does not accept 'steps'",
                      "'total_iterations'");
    SA_EXPECT_FAILURE(
        read_linear_schedule_section(section_from(R"({"total_iterations": 1.5})")),
        StatusCode::InvalidDescription, "schedule 'total_iterations'", "whole number");
    SA_EXPECT_FAILURE(
        read_linear_schedule_section(section_from(R"({"base_rate": 1.0, "final_rate": 2.0})")),
        StatusCode::InvalidDescription, "schedule: ", "above the base rate");
    SA_EXPECT_FAILURE(read_linear_schedule_section(section_from("[]")),
                      StatusCode::InvalidDescription, "schedule must be an object");
}

/** @brief Tests that the writer refuses a rate JSON cannot hold and what the check refuses. */
TEST(Small_LinearScheduleSection, TheWriterRefusesWhatASectionCannotHold)
{
    LinearSchedule infinite = make_schedule();
    infinite.base_rate = std::numeric_limits<double>::infinity();
    SA_EXPECT_FAILURE(write_linear_schedule_section(infinite), StatusCode::InvalidDescription,
                      "schedule 'base_rate'", "finite");

    LinearSchedule rising = make_schedule();
    rising.final_rate = 1.0;
    SA_EXPECT_FAILURE(write_linear_schedule_section(rising), StatusCode::InvalidDescription,
                      "schedule: ", "above the base rate");
}

/** @brief Tests that a schedule held for a run gives the rates and the section of its curve. */
TEST(Small_LinearScheduleSection, AHeldScheduleGivesTheRatesAndTheSectionOfItsCurve)
{
    const LinearSchedule curve = make_schedule();

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RateSchedule> held, make_rate_schedule(curve));
    SA_ASSERT_OK_AND_ASSIGN(const Value section, held->to_config());
    SA_ASSERT_OK_AND_ASSIGN(const LinearSchedule read, read_linear_schedule_section(section));

    EXPECT_EQ(held->type_name(), "linear");
    EXPECT_EQ(held->base_rate(), 0.5);
    EXPECT_EQ(held->rate_at(1), 0.25);
    EXPECT_EQ(held->rate_at(6), 0.375);
    EXPECT_EQ(held->rate_at(10), 0.25);
    EXPECT_EQ(held->describe(), curve.describe());
    EXPECT_EQ(read.total_iterations, 10);
    EXPECT_EQ(read.final_rate, 0.25);
}

/** @brief Tests that a section is read as the schedule of a run, and refused as the reader does. */
TEST(Small_LinearScheduleSection, ASectionIsReadAsTheScheduleOfARun)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RateSchedule> held,
                            make_linear_schedule(section_from(K_SECTION)));

    EXPECT_EQ(held->type_name(), "linear");
    EXPECT_EQ(held->rate_at(6), 0.375);
    SA_EXPECT_FAILURE(make_linear_schedule(section_from(R"({"total_iterations": 1.5})")),
                      StatusCode::InvalidDescription, "schedule 'total_iterations'",
                      "whole number");
}
