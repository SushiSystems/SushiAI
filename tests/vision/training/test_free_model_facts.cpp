/**************************************************************************/
/* test_free_model_facts.cpp                                              */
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
 * @file test_free_model_facts.cpp
 * @brief Tests the facts derived from the ports of a detect head over a 64 by 64 input.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/vision/blocks/detect_head.hpp>
#include <SushiAI/vision/training/free_model_facts.hpp>

using namespace SushiAI;
using Vision::Blocks::DetectHead;
using Vision::Blocks::DetectOptions;
using Vision::Training::derive_free_model_facts;
using Vision::Training::FreeModelFacts;

namespace
{
    /** @brief Holds the class count of the fixture. */
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Holds the batch extent of the published outputs. */
    constexpr std::int64_t K_BATCH = 2;

    /** @brief Holds the H and the W of each level over a 64 by 64 input. */
    constexpr std::array<std::int64_t, 3> K_SIDES = {8, 4, 2};

    /** @brief Holds the channels of each level's feature map. */
    constexpr std::array<std::int64_t, 3> K_WIDTHS = {16, 32, 64};

    /** @brief Holds the [H, W, C] input sample of the fixture. */
    const Shape K_INPUT{64, 64, 3};

    /** @brief Builds a head over K_SIDES and returns its ports as published outputs. */
    std::vector<Train::OutputShape> published_ports(const DetectOptions& options)
    {
        std::vector<Shape> levels;
        for (std::size_t level = 0; level < K_SIDES.size(); ++level)
            levels.push_back(Shape{K_SIDES[level], K_SIDES[level], K_WIDTHS[level]});

        Result<std::unique_ptr<DetectHead>> made = DetectHead::create(
            NN::ShapeSpan(levels.data(), levels.size()), K_CLASSES, NN::NormOptions{}, options);
        EXPECT_TRUE(made.status().is_ok());
        std::vector<Train::OutputShape> outputs;
        if (!made.status().is_ok())
            return outputs;

        for (const NN::Port& port : made.value()->ports())
        {
            const Shape& shape = port.shape;
            outputs.push_back(Train::OutputShape{
                port.name, Shape{K_BATCH, shape.dim(0), shape.dim(1), shape.dim(2)}});
        }
        return outputs;
    }

    /** @brief Provides the level of each of the three levels of the fixture. */
    class Small_TrainingFreeModelFactsLevel : public ::testing::TestWithParam<std::size_t>
    {

    };
} // namespace

/** @brief Tests that a three-level head gives reg_max 1, its classes and a one-to-one copy. */
TEST(Small_TrainingFreeModelFacts, AThreeLevelHeadGivesItsCountsAndTheOneToOneFlag)
{
    const std::vector<Train::OutputShape> outputs = published_ports(DetectOptions());
    SA_ASSERT_OK_AND_ASSIGN(const FreeModelFacts facts, derive_free_model_facts(K_INPUT, outputs));

    EXPECT_EQ(facts.reg_max, 1);
    EXPECT_EQ(facts.classes, K_CLASSES);
    EXPECT_TRUE(facts.has_one_to_one);
    EXPECT_EQ(facts.levels.size(), 3u);
}

/** @brief Tests that a level has the stride and the sides its grid gives over the input. */
TEST_P(Small_TrainingFreeModelFactsLevel, ALevelGivesItsStrideAndSides)
{
    const std::size_t level = GetParam();
    const std::vector<Train::OutputShape> outputs = published_ports(DetectOptions());
    SA_ASSERT_OK_AND_ASSIGN(const FreeModelFacts facts, derive_free_model_facts(K_INPUT, outputs));
    ASSERT_EQ(facts.levels.size(), 3u);

    EXPECT_EQ(facts.levels[level].stride, 64 / K_SIDES[level]);
    EXPECT_EQ(facts.levels[level].height, K_SIDES[level]);
    EXPECT_EQ(facts.levels[level].width, K_SIDES[level]);
}

/** @brief Tests that a level names the ports of both copies by its index. */
TEST_P(Small_TrainingFreeModelFactsLevel, ALevelNamesThePortsOfBothCopies)
{
    const std::size_t level = GetParam();
    const std::string index = std::to_string(level);
    const std::vector<Train::OutputShape> outputs = published_ports(DetectOptions());
    SA_ASSERT_OK_AND_ASSIGN(const FreeModelFacts facts, derive_free_model_facts(K_INPUT, outputs));
    ASSERT_EQ(facts.levels.size(), 3u);

    EXPECT_EQ(facts.levels[level].one_to_many.boxes, "one2many.level" + index + ".boxes");
    EXPECT_EQ(facts.levels[level].one_to_many.scores, "one2many.level" + index + ".scores");
    EXPECT_EQ(facts.levels[level].one_to_one.boxes, "one2one.level" + index + ".boxes");
    EXPECT_EQ(facts.levels[level].one_to_one.scores, "one2one.level" + index + ".scores");
}

INSTANTIATE_TEST_SUITE_P(Levels, Small_TrainingFreeModelFactsLevel,
                         ::testing::Values(0u, 1u, 2u));

/** @brief Tests that a single-copy head of reg_max 16 gives reg_max 16 and no one-to-one. */
TEST(Small_TrainingFreeModelFacts, ASingleCopyHeadGivesItsRegMax)
{
    DetectOptions options;
    options.reg_max = 16;
    options.end2end = false;
    const std::vector<Train::OutputShape> outputs = published_ports(options);
    SA_ASSERT_OK_AND_ASSIGN(const FreeModelFacts facts, derive_free_model_facts(K_INPUT, outputs));

    EXPECT_EQ(facts.reg_max, 16);
    EXPECT_TRUE(facts.has_one_to_many);
    EXPECT_FALSE(facts.has_one_to_one);
    ASSERT_EQ(facts.levels.size(), 3u);
    EXPECT_TRUE(facts.levels[0].one_to_one.boxes.empty());
}

/** @brief Tests that the one-to-one copy alone gives the levels and is named as the only one. */
TEST(Small_TrainingFreeModelFacts, TheOneToOneCopyAloneGivesTheLevels)
{
    const std::vector<Train::OutputShape> both = published_ports(DetectOptions());
    const std::vector<Train::OutputShape> outputs(
        both.begin() + static_cast<std::ptrdiff_t>(both.size() / 2), both.end());
    SA_ASSERT_OK_AND_ASSIGN(const FreeModelFacts facts, derive_free_model_facts(K_INPUT, outputs));

    EXPECT_FALSE(facts.has_one_to_many);
    EXPECT_TRUE(facts.has_one_to_one);
    ASSERT_EQ(facts.levels.size(), 3u);
    EXPECT_EQ(facts.levels[2].stride, 32);
    EXPECT_TRUE(facts.levels[2].one_to_many.boxes.empty());
}

/** @brief Tests that a level that does not divide the input is refused, naming its port. */
TEST(Small_TrainingFreeModelFacts, RefusesALevelThatDoesNotDivideTheInput)
{
    const std::vector<Train::OutputShape> outputs = published_ports(DetectOptions());

    SA_EXPECT_FAILURE(derive_free_model_facts(Shape{60, 60, 3}, outputs),
                      StatusCode::InvalidDescription, "'one2many.level0.boxes'", "8 by 8",
                      "60 by 60");
}

/** @brief Tests that an input that is not square is refused, naming the first port. */
TEST(Small_TrainingFreeModelFacts, RefusesAnInputThatIsNotSquare)
{
    const std::vector<Train::OutputShape> outputs = published_ports(DetectOptions());

    SA_EXPECT_FAILURE(derive_free_model_facts(Shape{64, 32, 3}, outputs),
                      StatusCode::InvalidDescription, "'one2many.level0.boxes'",
                      "equal along H and W");
}

/** @brief Tests that a model without the detect ports under their own names is refused. */
TEST(Small_TrainingFreeModelFacts, RefusesOutputsWithoutTheDetectPorts)
{
    const std::vector<Train::OutputShape> outputs = {
        Train::OutputShape{"boxes", Shape{K_BATCH, 8, 8, 4}}};
    SA_EXPECT_FAILURE(derive_free_model_facts(K_INPUT, outputs), StatusCode::InvalidDescription,
                      "'one2many.level0.boxes'");
}
