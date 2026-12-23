/**************************************************************************/
/* test_rate_schedule.cpp                                                 */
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
 * @file test_rate_schedule.cpp
 * @brief Tests the schedule of a run: read by its type, asked for a rate and written back.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>
#include <string_view>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/cosine_schedule.hpp>
#include <SushiAI/optim/cosine_schedule_section.hpp>
#include <SushiAI/optim/rate_schedule.hpp>
#include <SushiAI/optim/rate_schedule_section.hpp>
#include <SushiAI/optim/run_schedule.hpp>
#include <SushiAI/optim/step_schedule.hpp>
#include <SushiAI/optim/step_schedule_section.hpp>

namespace
{
    using SushiAI::Test::require_value;
    using SushiAI::StatusCode;
    using SushiAI::Config::Value;
    using SushiAI::Optim::CosineSchedule;
    using SushiAI::Optim::make_rate_schedule;
    using SushiAI::Optim::RateSchedule;
    using SushiAI::Optim::read_rate_schedule;
    using SushiAI::Optim::read_rate_schedule_section;
    using SushiAI::Optim::StepSchedule;
    using SushiAI::Optim::write_rate_schedule_section;

    /** @brief Names the schedule a reader returns. */
    using Held = std::unique_ptr<RateSchedule>;

    /** @brief Holds a step section with a rate and one step. */
    constexpr std::string_view K_STEP_SECTION = R"({
        "type": "step",
        "base_rate": 0.5,
        "steps": [3],
        "scales": [0.5]
    })";

    /** @brief Holds a cosine section with a rate, a warm-up and a decay. */
    constexpr std::string_view K_COSINE_SECTION = R"({
        "type": "cosine",
        "base_rate": 0.25,
        "warmup_iterations": 2,
        "total_iterations": 10,
        "final_rate": 0.125
    })";

    /** @brief Parses @p text as a section of a training file. */
    Value section_from(std::string_view text)
    {
        return require_value(SushiAI::Config::parse_json(text, "<test>"));
    }
} // namespace

/** @brief Tests that "step" and "cosine" each read as the schedule of that type. */
TEST(Small_RateSchedule, ASectionIsReadByTheTypeItStates)
{
    SA_ASSERT_OK_AND_ASSIGN(const Held step,
                            read_rate_schedule_section(section_from(K_STEP_SECTION)));
    SA_ASSERT_OK_AND_ASSIGN(const Held cosine,
                            read_rate_schedule_section(section_from(K_COSINE_SECTION)));

    ASSERT_NE(step, nullptr);
    ASSERT_NE(cosine, nullptr);
    EXPECT_EQ(step->type_name(), "step");
    EXPECT_EQ(cosine->type_name(), "cosine");
}

/** @brief Tests that a section that states no type is read as a step schedule. */
TEST(Small_RateSchedule, ASectionWithoutATypeIsAStepSchedule)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const Held read, read_rate_schedule_section(section_from(R"({"base_rate": 0.5})")));

    ASSERT_NE(read, nullptr);
    EXPECT_EQ(read->type_name(), "step");
}

/** @brief Tests that a type no schedule has is refused with every type there is. */
TEST(Small_RateSchedule, AnUnknownTypeIsRefusedWithTheTypesThereAre)
{
    SA_EXPECT_FAILURE(
        read_rate_schedule_section(section_from(R"({"type": "staircase", "base_rate": 0.5})")),
        StatusCode::InvalidDescription, "schedule 'type' is 'staircase'", "'step'", "'cosine'",
        "'wsd'", "'one_cycle'", "'cosine_restarts'", "'linear'", "'inverse_sqrt'");
    SA_EXPECT_FAILURE(read_rate_schedule_section(section_from(R"({"type": 3})")),
                      StatusCode::InvalidDescription, "schedule 'type' must be a string");
    SA_EXPECT_FAILURE(read_rate_schedule_section(section_from("7")),
                      StatusCode::InvalidDescription, "schedule must be an object");
}

/** @brief Tests that a key of one type is refused in a section of the other. */
TEST(Small_RateSchedule, AKeyOfAnotherTypeIsRefused)
{
    SA_EXPECT_FAILURE(
        read_rate_schedule_section(section_from(R"({"type": "cosine", "steps": [1]})")),
        StatusCode::InvalidDescription, "does not accept 'steps'");
    SA_EXPECT_FAILURE(
        read_rate_schedule_section(section_from(R"({"type": "step", "final_rate": 0.1})")),
        StatusCode::InvalidDescription, "does not accept 'final_rate'");
}

/** @brief Tests that the rate and the base rate of a schedule are those of its curve. */
TEST(Small_RateSchedule, TheRateIsThatOfTheCurveRead)
{
    SA_ASSERT_OK_AND_ASSIGN(const Held step,
                            read_rate_schedule_section(section_from(K_STEP_SECTION)));
    SA_ASSERT_OK_AND_ASSIGN(const Held cosine,
                            read_rate_schedule_section(section_from(K_COSINE_SECTION)));

    EXPECT_EQ(step->rate_at(2), 0.5);
    EXPECT_EQ(step->rate_at(3), 0.25);
    EXPECT_EQ(cosine->rate_at(1), 0.125);
    EXPECT_EQ(cosine->rate_at(10), 0.125);
    EXPECT_EQ(step->base_rate(), 0.5);
    EXPECT_EQ(cosine->base_rate(), 0.25);
}

/** @brief Tests that a written section states the type of the schedule and reads back. */
TEST(Small_RateSchedule, AWrittenSectionStatesItsTypeAndReadsBack)
{
    SA_ASSERT_OK_AND_ASSIGN(const Held cosine,
                            read_rate_schedule_section(section_from(K_COSINE_SECTION)));
    SA_ASSERT_OK_AND_ASSIGN(const Value written, write_rate_schedule_section(*cosine));
    SA_ASSERT_OK_AND_ASSIGN(const Held read, read_rate_schedule_section(written));

    EXPECT_EQ(require_value(require_value(written.at("type", "section")).as_string("type")),
              "cosine");
    EXPECT_EQ(read->type_name(), "cosine");
    EXPECT_EQ(read->base_rate(), 0.25);
    EXPECT_EQ(read->rate_at(1), 0.125);
}

/** @brief Tests that a run reads a cosine section as a cosine schedule. */
TEST(Small_RateSchedule, ARunReadsACosineSection)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const Held read, read_rate_schedule(section_from(K_COSINE_SECTION), section_from("{}")));

    ASSERT_NE(read, nullptr);
    EXPECT_EQ(read->type_name(), "cosine");
}

/** @brief Tests that a curve is checked by the validation of its own type before it is held. */
TEST(Small_RateSchedule, ACurveIsCheckedByItsOwnValidationBeforeItIsHeld)
{
    StepSchedule uneven;
    uneven.base_rate = 0.5;
    uneven.steps = {2, 5};
    uneven.scales = {0.5};
    CosineSchedule cosine;
    cosine.base_rate = 0.5;
    cosine.total_iterations = 10;

    SA_EXPECT_FAILURE(make_rate_schedule(uneven), StatusCode::InvalidDescription, "2 steps",
                      "1 scales");
    SA_ASSERT_OK_AND_ASSIGN(const Held held, make_rate_schedule(cosine));
    EXPECT_EQ(held->type_name(), "cosine");
}

/** @brief Tests that a schedule prints the line of its curve. */
TEST(Small_RateSchedule, AScheduleDescribesItselfAsItsCurveDoes)
{
    StepSchedule step;
    step.base_rate = 0.5;
    step.warmup_iterations = 3;
    step.steps = {7};
    step.scales = {0.5};

    SA_ASSERT_OK_AND_ASSIGN(const Held held, make_rate_schedule(step));

    EXPECT_EQ(held->describe(), "scheduled from 0.5, 3 warm-up iterations, 1 steps");
    EXPECT_EQ(held->describe(), step.describe());
}
