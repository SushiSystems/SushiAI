/**************************************************************************/
/* test_yolox_objective_factory.cpp                                       */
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
 * @file test_yolox_objective_factory.cpp
 * @brief Tests building the YOLOX objective from an objective section.
 * @author Mustafa Garip
 */

#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/vision/detect/yolox/yolox_head_contract.hpp>
#include <SushiAI/vision/detect/yolox/yolox_task.hpp>
#include <SushiAI/vision/training/yolox_objective_factory.hpp>

using namespace SushiAI;
using Vision::Training::YoloxObjective;

namespace
{
    /** @brief Returns the context of a [64, 64, 3] model of one stride-8 level, two classes. */
    Train::ObjectiveContext make_context()
    {
        namespace Yolox = Vision::Detect::Yolox;

        Train::ObjectiveContext given;
        given.batch = 2;
        given.classes = 2;
        given.input_sample = Shape{64, 64, 3};
        given.task = Yolox::write_yolox_task(Yolox::YoloxTask{}).value();
        given.outputs = {
            {Yolox::yolox_port_name(0, Yolox::K_YOLOX_CLASSES), Shape{2, 8, 8, 2}},
            {Yolox::yolox_port_name(0, Yolox::K_YOLOX_BOXES), Shape{2, 8, 8, 4}},
            {Yolox::yolox_port_name(0, Yolox::K_YOLOX_OBJECTNESS), Shape{2, 8, 8, 1}}};
        return given;
    }

    /** @brief Builds the objective the section @p text states over @p given. */
    Result<YoloxObjective> build(const Train::ObjectiveContext& given, const char* text)
    {
        SA_TRY_ASSIGN(const Config::Value section, Config::parse_json(text, "<test>"));
        return Vision::Training::build_yolox_objective(given, section);
    }
} // namespace

/** @brief Tests that the facts come from the ports of the model. */
TEST(Small_YoloxObjectiveFactory, DerivesTheFactsFromThePorts)
{
    SA_ASSERT_OK_AND_ASSIGN(const YoloxObjective objective,
                            build(make_context(), R"({"type": "yolox"})"));

    EXPECT_EQ(objective.facts().classes, 2);
    ASSERT_EQ(objective.facts().levels.size(), 1u);
    EXPECT_EQ(objective.facts().levels[0].stride, 8);
    EXPECT_FALSE(objective.reads_sample_weight());
}

/** @brief Tests that a section stating sample_weight makes the objective ask for it. */
TEST(Small_YoloxObjectiveFactory, ASectionWithSampleWeightReadsTheWeights)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const YoloxObjective objective,
        build(make_context(), R"({"type": "yolox", "sample_weight": true})"));

    EXPECT_TRUE(objective.reads_sample_weight());
}

/** @brief Tests that a model file without a task is refused. */
TEST(Small_YoloxObjectiveFactory, RefusesAModelWithoutATask)
{
    Train::ObjectiveContext given = make_context();
    given.task = Config::Value();

    SA_EXPECT_FAILURE(build(given, R"({"type": "yolox"})"), StatusCode::InvalidDescription,
                      "task");
}

/** @brief Tests that a key of another objective is refused by name. */
TEST(Small_YoloxObjectiveFactory, RefusesAKeyItDoesNotRead)
{
    SA_EXPECT_FAILURE(build(make_context(), R"({"type": "yolox", "reg_max": 16})"),
                      StatusCode::InvalidDescription, "reg_max");
}

/** @brief Tests that data of another class count than the ports is refused. */
TEST(Small_YoloxObjectiveFactory, RefusesDataOfAnotherClassCount)
{
    Train::ObjectiveContext given = make_context();
    given.classes = 5;

    SA_EXPECT_FAILURE(build(given, R"({"type": "yolox"})"), StatusCode::Incompatible,
                      "5 classes");
}

/** @brief Tests that the registry's factory names the row in its refusal. */
TEST(Small_YoloxObjectiveFactory, TheRegistryFactoryNamesTheRowInARefusal)
{
    SA_ASSERT_OK_AND_ASSIGN(const Config::Value section,
                            Config::parse_json(R"({"type": "yolox", "box_gain": 0})", "<test>"));

    SA_EXPECT_FAILURE(
        Vision::Training::make_yolox_objective(make_context(), section, "row yolox"),
        StatusCode::InvalidDescription, "row yolox", "box_gain");
}
