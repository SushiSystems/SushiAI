/**************************************************************************/
/* test_detection_loss.cpp                                                */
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
 * @file test_detection_loss.cpp
 * @brief Tests the backward rules of the summed detection losses against those of the primitive
 *        operations they stand for.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/autograd/rules/detection_loss.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>
#include <support/detection_loss_graphs.hpp>
#include <tolerance.hpp>
#include "rule_gradient_support.hpp"

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/core/autograd/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /**
     * @brief Bounds the difference of two FLOAT64 gradients of magnitude below 20 whose terms
     *        divide by overlaps no smaller than 1/64: 1048576 unit roundoffs.
     */
    constexpr double K_GRADIENT_BOUND = 1048576.0 * TestSupport::unit_roundoff<double>();

    /** @brief Expects each element of @p actual within K_GRADIENT_BOUND of @p expected. */
    void expect_same_gradient(const std::vector<double>& actual,
                              const std::vector<double>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t at = 0; at < expected.size(); ++at)
            EXPECT_NEAR(actual[at], expected[at], K_GRADIENT_BOUND) << at;
    }
} // namespace

/** @brief Tests that the table pairs both losses with their own rules. */
TEST(Small_DetectionLossRules, TheTablePairsEachLossWithItsRule)
{
    ASSERT_EQ(Autograd::K_DETECTION_LOSS_RULES.size(), 2u);
    EXPECT_EQ(Autograd::K_DETECTION_LOSS_RULES[0].op, Ops::K_LOGISTIC_LOSS.id);
    EXPECT_EQ(Autograd::K_DETECTION_LOSS_RULES[0].rule, &Autograd::logistic_loss_backward);
    EXPECT_EQ(Autograd::K_DETECTION_LOSS_RULES[1].op, Ops::K_FREE_BOX_LOSS.id);
    EXPECT_EQ(Autograd::K_DETECTION_LOSS_RULES[1].rule, &Autograd::free_box_loss_backward);
}

/** @brief Tests that a target on a gradient path is refused by name. */
TEST(Small_DetectionLossRules, ATargetThatNeedsAGradientIsRefused)
{
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID logits = builder.parameter(Shape{2, 3}, "logits");
    const Graph::ValueID targets = builder.parameter(Shape{2, 3}, "targets");
    const Graph::ValueID loss = Graph::Traced(builder.logistic_loss(logits, targets)).value();

    const Result<std::vector<Graph::ValueID>> gradients = Autograd::differentiate(
        graph, loss, SushiRuntime::span<const Graph::ValueID>(&logits, 1));

    ASSERT_FALSE(gradients.has_value());
    EXPECT_EQ(gradients.status().code(), StatusCode::InvalidDescription);
    EXPECT_NE(gradients.status().message().find("LOGISTIC_LOSS"), std::string::npos);
}

/** @brief Tests the gradient by the logits against the rules of the primitive operations. */
TEST_F(Medium_Autograd, ALogisticLossDifferentiatesUnderItsWeights)
{
    const auto fused = SaTest::evaluate_logistic_loss(backend(), true);
    const auto primitive = SaTest::evaluate_logistic_loss(backend(), false);

    expect_same_gradient(fused.first, primitive.first);
}

/** @brief Tests the gradient by one distance a side, unassigned and apart boxes included. */
TEST_F(Medium_Autograd, TheBoxLossOfDistancesDifferentiatesAtEachSide)
{
    const SaTest::BoxLossRun fused =
        SaTest::evaluate_box_loss(backend(), 1, SaTest::emit_fused_box_loss);
    const SaTest::BoxLossRun primitive =
        SaTest::evaluate_box_loss(backend(), 1, SaTest::emit_primitive_box_loss);

    expect_same_gradient(fused.gradient, primitive.gradient);
}

/** @brief Tests the gradient by the logits of several bins, through both sums at once. */
TEST_F(Medium_Autograd, TheBoxLossOfBinsDifferentiatesThroughBothSums)
{
    const SaTest::BoxLossRun fused =
        SaTest::evaluate_box_loss(backend(), 5, SaTest::emit_fused_box_loss);
    const SaTest::BoxLossRun primitive =
        SaTest::evaluate_box_loss(backend(), 5, SaTest::emit_primitive_box_loss);

    expect_same_gradient(fused.gradient, primitive.gradient);
}
