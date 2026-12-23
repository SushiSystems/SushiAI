/**************************************************************************/
/* test_term_weights.cpp                                                  */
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
 * @file test_term_weights.cpp
 * @brief Tests the constant weights of a composite objective.
 * @author Mustafa Garip
 */

#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/term_weights.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

/** @brief Tests that a weight of 1 emits no node and another weight one scale node. */
TEST(Small_FixedTermWeights, OnlyAWeightOtherThanOneEmitsANode)
{
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID loss = builder.input(Shape{1}, "loss");
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<const Train::TermWeights> weights,
                            Train::make_fixed_term_weights({1.0, 0.5}));
    Train::ObjectiveLeaves leaves;
    weights->declare(builder, leaves);
    const std::size_t nodes = graph.node_count();

    SA_ASSERT_OK_AND_ASSIGN(const Graph::ValueID kept,
                            weights->weigh(builder, graph, loss, 0, leaves));
    EXPECT_EQ(kept, loss);
    EXPECT_EQ(graph.node_count(), nodes);

    SA_ASSERT_OK_AND_ASSIGN(const Graph::ValueID halved,
                            weights->weigh(builder, graph, loss, 1, leaves));
    EXPECT_NE(halved, loss);
    EXPECT_EQ(graph.node_count(), nodes + 1);
    EXPECT_TRUE(leaves.all().empty());
}
