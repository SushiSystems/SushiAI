/**************************************************************************/
/* test_rate_schedule_section.cpp                                         */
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
 * @file test_rate_schedule_section.cpp
 * @brief Tests that the schedule of a run is written as the section of its own type.
 * @author Mustafa Garip
 */

#include <limits>
#include <memory>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/cosine_schedule.hpp>
#include <SushiAI/optim/cosine_schedule_section.hpp>
#include <SushiAI/optim/rate_schedule.hpp>
#include <SushiAI/optim/rate_schedule_section.hpp>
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
    using SushiAI::Optim::read_rate_schedule_section;
    using SushiAI::Optim::StepSchedule;
    using SushiAI::Optim::write_rate_schedule_section;

    /** @brief Names the schedule a reader returns. */
    using Held = std::unique_ptr<RateSchedule>;
} // namespace

/** @brief Tests that a step schedule is written as "step" and reads back as a step schedule. */
TEST(Small_RateScheduleSection, AStepScheduleIsWrittenAsStep)
{
    StepSchedule schedule;
    schedule.base_rate = 0.5;
    schedule.steps = {3};
    schedule.scales = {0.5};

    SA_ASSERT_OK_AND_ASSIGN(const Held held, make_rate_schedule(schedule));
    SA_ASSERT_OK_AND_ASSIGN(const Value written, write_rate_schedule_section(*held));
    SA_ASSERT_OK_AND_ASSIGN(const Held read, read_rate_schedule_section(written));

    EXPECT_EQ(require_value(require_value(written.at("type", "section")).as_string("type")),
              "step");
    EXPECT_EQ(read->type_name(), "step");
    EXPECT_EQ(read->base_rate(), 0.5);
    EXPECT_EQ(read->rate_at(2), 0.5);
    EXPECT_EQ(read->rate_at(3), 0.25);
}

/** @brief Tests that a cosine schedule is written under the cosine type. */
TEST(Small_RateScheduleSection, ACosineScheduleIsWrittenAsCosine)
{
    CosineSchedule schedule;
    schedule.base_rate = 0.25;
    schedule.total_iterations = 10;
    schedule.final_rate = 0.125;

    SA_ASSERT_OK_AND_ASSIGN(const Held held, make_rate_schedule(schedule));
    SA_ASSERT_OK_AND_ASSIGN(const Value written, write_rate_schedule_section(*held));

    EXPECT_EQ(require_value(require_value(written.at("type", "section")).as_string("type")),
              SushiAI::Optim::K_COSINE_SCHEDULE_TYPE);
}

/** @brief Tests that a curve its section cannot hold is refused before it is held. */
TEST(Small_RateScheduleSection, ACurveItsSectionCannotHoldIsNotHeld)
{
    StepSchedule schedule;
    schedule.base_rate = std::numeric_limits<double>::infinity();

    SA_EXPECT_FAILURE(make_rate_schedule(schedule), StatusCode::InvalidDescription,
                      "'base_rate'", "finite");
}
