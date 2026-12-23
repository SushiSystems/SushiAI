/**************************************************************************/
/* test_class_vector.cpp                                                  */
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
 * @file test_class_vector.cpp
 * @brief Tests ClassVector and the readers of one value per class.
 * @author Mustafa Garip
 */

#include <limits>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/class_vector.hpp>
#include <SushiAI/train/objective.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns the parsed object of @p text. */
    Config::Value parsed(const char* text)
    {
        return SaTest::require_value(Config::parse_json(text, "<test>"));
    }
} // namespace

/** @brief Tests that a vector refuses no value and a value that is not finite. */
TEST(Small_ClassVector, MakeRefusesAnEmptyOrNonFiniteList)
{
    SA_EXPECT_FAILURE(Train::ClassVector::make({}).status(), StatusCode::InvalidDescription,
                      "none");
    SA_EXPECT_FAILURE(
        Train::ClassVector::make({1.0, std::numeric_limits<double>::infinity()}).status(),
        StatusCode::InvalidDescription, "class 1");
}

/** @brief Tests that an absent vector declares no leaf and a present one a [C] leaf. */
TEST(Small_ClassVector, OnlyAPresentVectorDeclaresALeaf)
{
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    Train::ObjectiveLeaves leaves;

    Train::ClassVector().declare(builder, leaves, "absent", DType::Float32);
    SaTest::require_value(Train::ClassVector::make({1.0, 2.0, 3.0}))
        .declare(builder, leaves, "weights", DType::Float32);

    EXPECT_FALSE(leaves.has("absent"));
    EXPECT_EQ(graph.value(leaves.at("weights")).shape, (Shape{3}));
}

/** @brief Tests that class weights are read for their class count and refused below 0. */
TEST(Small_ClassVector, ClassWeightsAreOnePerClassAndAtLeastZero)
{
    SA_ASSERT_OK_AND_ASSIGN(const Train::ClassVector absent,
                            Train::read_class_weights(parsed("{}"), 3, "objective"));
    EXPECT_FALSE(absent.is_present());

    SA_ASSERT_OK_AND_ASSIGN(
        const Train::ClassVector weights,
        Train::read_class_weights(parsed(R"({"class_weights": [1, 0.5, 2]})"), 3, "objective"));
    EXPECT_EQ(weights.values(), (std::vector<double>{1.0, 0.5, 2.0}));

    SA_EXPECT_FAILURE(
        Train::read_class_weights(parsed(R"({"class_weights": [1, 2]})"), 3, "objective")
            .status(),
        StatusCode::InvalidDescription, "3 classes");
    SA_EXPECT_FAILURE(
        Train::read_class_weights(parsed(R"({"class_weights": [1, -1, 2]})"), 3, "objective")
            .status(),
        StatusCode::InvalidDescription, "at least 0");
}
