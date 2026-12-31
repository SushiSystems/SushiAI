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
 * @brief Tests the lowering rows of the summed detection losses: the table and the sums.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/graph/lowering/all.hpp>
#include <SushiAI/graph/lowering/detection_loss.hpp>
#include <SushiAI/ops/ops.hpp>
#include <support/detection_loss_graphs.hpp>
#include <support/test_names.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/core/graph/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Pairs an operation with the row the header names for it. */
    struct ExpectedRow
    {
        std::size_t index;        /**< The position of the row in the table. */
        OpID op;                  /**< The operation. */
        Graph::LoweringRule rule; /**< The row that lowers it. */
    };

    /** @brief Runs once per row of the table. */
    class Small_DetectionLossRow : public ::testing::TestWithParam<ExpectedRow>
    {

    };

    /** @brief Lists the rows in the order the header writes them. */
    const std::array<ExpectedRow, 4> K_EXPECTED_ROWS = {{
        {0, Ops::K_LOGISTIC_LOSS.id, &Graph::lower_logistic_loss},
        {1, Ops::K_LOGISTIC_LOSS_BACKWARD.id, &Graph::lower_logistic_loss_backward},
        {2, Ops::K_FREE_BOX_LOSS.id, &Graph::lower_free_box_loss},
        {3, Ops::K_FREE_BOX_LOSS_BACKWARD.id, &Graph::lower_free_box_loss_backward},
    }};

    /** @brief Provides the engine the sums run on. */
    class Medium_DetectionLossSums : public SaTest::EngineTest
    {

    };

    /**
     * @brief Bounds the difference of two spellings of one FLOAT64 sum of at most 60 terms of
     *        magnitude below 40: 65536 unit roundoffs, relative to 1.
     */
    constexpr double K_SUM_BOUND = 65536.0 * TestSupport::unit_roundoff<double>();
} // namespace

/** @brief Tests that the table holds one row for each row the header names, and no other. */
TEST(Small_DetectionLossLowerings, TheTableHoldsExactlyTheRowsTheHeaderNames)
{
    EXPECT_EQ(Graph::K_DETECTION_LOSS_LOWERINGS.size(), K_EXPECTED_ROWS.size());
}

/** @brief Tests that a row pairs its operation with the function the header names. */
TEST_P(Small_DetectionLossRow, EachRowPairsItsOperationWithItsLowering)
{
    const ExpectedRow row = GetParam();
    ASSERT_LT(row.index, Graph::K_DETECTION_LOSS_LOWERINGS.size());
    const Graph::LoweringEntry& entry = Graph::K_DETECTION_LOSS_LOWERINGS[row.index];

    EXPECT_EQ(entry.op, row.op);
    EXPECT_EQ(entry.rule, row.rule);
    EXPECT_EQ(entry.scratch, nullptr);
    EXPECT_EQ(Graph::find_lowering(row.op), row.rule);
}

INSTANTIATE_TEST_SUITE_P(, Small_DetectionLossRow, ::testing::ValuesIn(K_EXPECTED_ROWS),
                         [](const ::testing::TestParamInfo<ExpectedRow>& info)
                         {
                             std::string name(Ops::name_of(info.param.op));
                             name.replace(0, name.find('.') + 1, "");
                             return SaTest::parameter_name(name);
                         });

/** @brief Tests the box sum of one bin a side against its primitive operations. */
TEST_F(Medium_DetectionLossSums, TheBoxSumOfDistancesEqualsItsPrimitiveOperations)
{
    const SaTest::BoxLossRun fused =
        SaTest::evaluate_box_loss(backend(), 1, SaTest::emit_fused_box_loss);
    const SaTest::BoxLossRun primitive =
        SaTest::evaluate_box_loss(backend(), 1, SaTest::emit_primitive_box_loss);

    ASSERT_EQ(fused.sums.size(), 1u);
    EXPECT_NEAR(fused.sums[0], primitive.sums[0], K_SUM_BOUND);
    EXPECT_GT(primitive.sums[0], 0.0);
}

/** @brief Tests both sums of several bins a side against their primitive operations. */
TEST_F(Medium_DetectionLossSums, BothSumsOfBinsEqualTheirPrimitiveOperations)
{
    const SaTest::BoxLossRun fused =
        SaTest::evaluate_box_loss(backend(), 5, SaTest::emit_fused_box_loss);
    const SaTest::BoxLossRun primitive =
        SaTest::evaluate_box_loss(backend(), 5, SaTest::emit_primitive_box_loss);

    ASSERT_EQ(fused.sums.size(), 2u);
    EXPECT_NEAR(fused.sums[0], primitive.sums[0], K_SUM_BOUND);
    EXPECT_NEAR(fused.sums[1], primitive.sums[1], K_SUM_BOUND);
    EXPECT_GT(primitive.sums[1], 0.0);
}

/** @brief Tests the weighted logistic sum against its primitive operations. */
TEST_F(Medium_DetectionLossSums, TheLogisticSumEqualsItsPrimitiveOperations)
{
    const auto fused = SaTest::evaluate_logistic_loss(backend(), true);
    const auto primitive = SaTest::evaluate_logistic_loss(backend(), false);

    ASSERT_EQ(fused.second.size(), 1u);
    EXPECT_NEAR(fused.second[0], primitive.second[0], K_SUM_BOUND);
}

/** @brief Tests that logits past the range of the exponential keep the loss and its gradient. */
TEST_F(Medium_DetectionLossSums, ALogitPastTheExponentialsRangeKeepsAFiniteLoss)
{
    SaTest::LossGraph graph(Shape{1, 4}, {2000.0, -2000.0, 2000.0, -2000.0});
    const Graph::ValueID targets = graph.leaf(Shape{1, 4}, {1.0, 0.0, 0.0, 1.0});
    const Graph::ValueID loss =
        Graph::Traced(graph.builder().logistic_loss(graph.variable(), targets)).value();

    const auto [gradient, sums] =
        graph.run(backend(), Graph::Traced(graph.builder().scale(loss, 1.0)).value(), {loss});

    EXPECT_EQ(sums, (std::vector<double>{4000.0}));
    EXPECT_EQ(gradient, (std::vector<double>{0.0, 0.0, 1.0, -1.0}));
}
