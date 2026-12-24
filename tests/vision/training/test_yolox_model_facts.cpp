/**************************************************************************/
/* test_yolox_model_facts.cpp                                             */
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
 * @file test_yolox_model_facts.cpp
 * @brief Tests the facts derived from the output shapes of a traced YOLOX model.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/yolox/yolox_head_contract.hpp>
#include <SushiAI/vision/training/yolox_model_facts.hpp>

namespace
{
    using SushiAI::Shape;
    using SushiAI::StatusCode;
    using SushiAI::Vision::Training::YoloxModelFacts;
    using SushiAI::Vision::Training::derive_yolox_model_facts;
    namespace Train = SushiAI::Train;
    namespace Yolox = SushiAI::Vision::Detect::Yolox;

    /** @brief Appends the three ports of level @p level on a @p side by @p side grid. */
    void add_level(std::vector<Train::OutputShape>& outputs, std::size_t level, std::int64_t side)
    {
        outputs.push_back({Yolox::yolox_port_name(level, Yolox::K_YOLOX_CLASSES),
                           Shape{1, side, side, 2}});
        outputs.push_back({Yolox::yolox_port_name(level, Yolox::K_YOLOX_BOXES),
                           Shape{1, side, side, 4}});
        outputs.push_back({Yolox::yolox_port_name(level, Yolox::K_YOLOX_OBJECTNESS),
                           Shape{1, side, side, 1}});
    }

    /** @brief Derives the facts of @p outputs over a 64 by 64 RGB input. */
    auto derive(const std::vector<Train::OutputShape>& outputs)
    {
        return derive_yolox_model_facts(Shape{64, 64, 3}, outputs);
    }
} // namespace

/** @brief Tests that levels are read until the first absent one, with their strides. */
TEST(Small_YoloxModelFacts, DerivesEveryLevelThePortsState)
{
    std::vector<Train::OutputShape> outputs;
    add_level(outputs, 0, 8);
    add_level(outputs, 1, 4);

    SA_ASSERT_OK_AND_ASSIGN(const YoloxModelFacts facts, derive(outputs));

    ASSERT_EQ(facts.levels.size(), 2u);
    EXPECT_EQ(facts.levels[1].stride, 16);
    EXPECT_EQ(facts.classes, 2);
    EXPECT_EQ(facts.cells(), 80);
    EXPECT_EQ(facts.ports[0].boxes, "level0.boxes");
}

/** @brief Tests that a model without level 0 is refused, naming the missing output. */
TEST(Small_YoloxModelFacts, RefusesAModelWithoutLevelZero)
{
    SA_EXPECT_FAILURE(derive({}), StatusCode::InvalidDescription, "level0.classes");
}

/** @brief Tests that a port of rank 3 is refused, naming it. */
TEST(Small_YoloxModelFacts, RefusesAPortOfAnotherRank)
{
    std::vector<Train::OutputShape> outputs;
    add_level(outputs, 0, 8);
    outputs[2].shape = Shape{1, 64, 1};

    SA_EXPECT_FAILURE(derive(outputs), StatusCode::InvalidDescription, "level0.objectness");
}
