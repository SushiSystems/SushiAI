/**************************************************************************/
/* test_detection_decode.cpp                                              */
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
 * @file test_detection_decode.cpp
 * @brief Tests the lowering rows that decode detection heads against hand values.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/lowering/all.hpp>
#include <SushiAI/graph/lowering/detection_decode.hpp>
#include <SushiAI/graph/precision.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/core/graph/README.md.
namespace SaTest = SushiAI::Test;
using Graph::AnchorCoding;
using Graph::GraphBuilder;
using Graph::ValueID;

namespace
{
    /** @brief Pairs an operation with the row the header names for it. */
    struct ExpectedRow
    {
        OpID op;                  /**< The operation. */
        Graph::LoweringRule rule; /**< The row that lowers it. */
    };

    /** @brief Lists the rows in the order the header writes them. */
    const std::array<ExpectedRow, 3> K_EXPECTED_ROWS = {{
        {Ops::K_FREE_BOX_DECODE.id, &Graph::lower_free_box_decode},
        {Ops::K_ANCHOR_DECODE.id, &Graph::lower_anchor_decode},
        {Ops::K_TOP_ROWS.id, &Graph::lower_top_rows},
    }};

    /** @brief Runs once per row of the table. */
    class Small_DetectionDecodeRow : public ::testing::TestWithParam<std::size_t>
    {

    };

    /** @brief Holds a graph with one float32 input and the pool its values live in. */
    class Medium_DetectionDecode : public SaTest::EngineTest
    {
        protected:
            /** @brief Fills the input with @p values and runs the graph once. */
            void run(const std::vector<double>& values)
            {
                pool_ = std::make_unique<Graph::TensorPool>(*engine);
                SA_EXPECT_OK(pool_->materialise_leaves(graph_));
                SaTest::write_tensor(pool_->tensor(input_), values);
                std::unique_ptr<Graph::CompiledStep> step;
                SA_ASSERT_OK_AND_ASSIGN(
                    step, Graph::CompiledStep::compile(backend(), graph_, *pool_));
                SA_EXPECT_OK(step->run());
            }

            /** @brief Returns what the run wrote to @p value. */
            [[nodiscard]] std::vector<double> read(ValueID value) const
            {
                return SaTest::read_tensor(pool_->tensor(value));
            }

            /// @brief The graph under test.
            Graph::Graph graph_;

            /// @brief The builder over it.
            GraphBuilder builder_{graph_};

            /// @brief The one input of the graph; the case declares it.
            ValueID input_ = Graph::K_NO_VALUE;

            /// @brief The tensors of the graph.
            std::unique_ptr<Graph::TensorPool> pool_;
    };

    /** @brief Holds one coding and the box a slot of equal entries decodes to under it. */
    struct CodingCase
    {
        const char* name;           /**< The name of the case. */
        AnchorCoding coding;        /**< The coding. */
        double scale;               /**< The stretch of an offset. */
        double entry;               /**< Every entry of the slot. */
        std::array<double, 4> box;  /**< The box of cell (row 0, column 1). */
        double score;               /**< The score of each class. */
    };

    /** @brief Runs once per coding. */
    class Medium_AnchorCoding : public Medium_DetectionDecode,
                                public ::testing::WithParamInterface<CodingCase>
    {

    };

    /** @brief Returns the positions of the @p kept largest values of one row by a full sort. */
    std::vector<double> sorted_choice(const std::vector<double>& row, std::size_t kept)
    {
        std::vector<std::size_t> order(row.size());
        for (std::size_t at = 0; at < order.size(); ++at)
            order[at] = at;
        std::stable_sort(order.begin(), order.end(),
                         [&row](std::size_t a, std::size_t b) { return row[a] > row[b]; });
        order.resize(kept);
        std::sort(order.begin(), order.end());
        return std::vector<double>(order.begin(), order.end());
    }
} // namespace

/** @brief Tests that the table holds one row for each row the header names, and no other. */
TEST(Small_DetectionDecodeLowerings, TheTableHoldsExactlyTheRowsTheHeaderNames)
{
    EXPECT_EQ(Graph::K_DETECTION_DECODE_LOWERINGS.size(), K_EXPECTED_ROWS.size());
}

/** @brief Tests that a row pairs its operation with the function the header names. */
TEST_P(Small_DetectionDecodeRow, EachRowPairsItsOperationWithItsLowering)
{
    const ExpectedRow& row = K_EXPECTED_ROWS[GetParam()];

    EXPECT_EQ(Graph::K_DETECTION_DECODE_LOWERINGS[GetParam()].op, row.op);
    EXPECT_EQ(Graph::find_lowering(row.op), row.rule);
    EXPECT_FALSE(Graph::narrows_under_mixed_precision(row.op));
}

INSTANTIATE_TEST_SUITE_P(, Small_DetectionDecodeRow, ::testing::Values(0u, 1u, 2u));

/** @brief Tests that distances become a box about the centre of their cell, in pixels. */
TEST_F(Medium_DetectionDecode, DistancesBecomeABoxAboutTheCentreOfTheirCell)
{
    input_ = builder_.input(Shape{1, 1, 2, 4}, "sides");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID boxes, builder_.free_box_decode(input_, 8.0));

    ASSERT_NO_FATAL_FAILURE(run({1, 1, 2, 2, 0.5, 0.5, 0.5, 0.5}));

    EXPECT_EQ(read(boxes), (std::vector<double>{8, 8, 24, 24, 12, 4, 8, 8}));
}

/** @brief Tests that equal bins stand for the middle bin. */
TEST_F(Medium_DetectionDecode, EqualBinsStandForTheMiddleBin)
{
    input_ = builder_.input(Shape{1, 1, 1, 12}, "sides");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID boxes, builder_.free_box_decode(input_, 16.0));

    ASSERT_NO_FATAL_FAILURE(run(std::vector<double>(12, 0.0)));

    EXPECT_EQ(read(boxes), (std::vector<double>{8, 8, 32, 32}));
}

/** @brief Tests the box, the scores and the best score of the second slot of a cell. */
TEST_P(Medium_AnchorCoding, TheSecondSlotOfTheSecondCellDecodesToItsHandValues)
{
    const CodingCase& given = GetParam();
    Graph::AnchorSlot slot;
    slot.slot = 1;
    slot.coding = given.coding;
    slot.scale_xy = given.scale;
    slot.stride_x = 8.0;
    slot.stride_y = 16.0;
    slot.anchor_width = 10.0;
    slot.anchor_height = 20.0;
    input_ = builder_.input(Shape{1, 1, 2, 14}, "head");
    SA_ASSERT_OK_AND_ASSIGN(const Graph::AnchorDetections found,
                            builder_.anchor_decode(input_, 2, slot));

    ASSERT_NO_FATAL_FAILURE(run(std::vector<double>(28, given.entry)));

    const std::vector<double> boxes = read(found.boxes);
    ASSERT_EQ(boxes.size(), 8u);
    EXPECT_EQ(std::vector<double>(boxes.begin() + 4, boxes.end()),
              std::vector<double>(given.box.begin(), given.box.end()));
    EXPECT_EQ(read(found.scores), std::vector<double>(4, given.score));
    EXPECT_EQ(read(found.best), std::vector<double>(2, given.score));
}

INSTANTIATE_TEST_SUITE_P(
    , Medium_AnchorCoding,
    ::testing::Values(
        CodingCase{"Logistic", AnchorCoding::Logistic, 2.0, 0.0, {12, 8, 10, 20}, 0.25},
        CodingCase{"SquaredLogistic", AnchorCoding::SquaredLogistic, 2.0, 0.0,
                   {12, 8, 10, 20}, 0.25},
        CodingCase{"Activated", AnchorCoding::Activated, 1.0, 0.25, {10, 4, 2.5, 5}, 0.0625},
        CodingCase{"Offset", AnchorCoding::Offset, 1.0, 0.0, {8, 0, 10, 20}, 0.25}),
    [](const ::testing::TestParamInfo<CodingCase>& info) { return info.param.name; });

/** @brief Tests that the best score of a row is its largest and that a NaN is not hidden. */
TEST_F(Medium_DetectionDecode, TheBestScoreIsTheLargestAndKeepsANaN)
{
    Graph::AnchorSlot slot;
    slot.coding = AnchorCoding::Activated;
    input_ = builder_.input(Shape{2, 1, 1, 8}, "head");
    SA_ASSERT_OK_AND_ASSIGN(const Graph::AnchorDetections found,
                            builder_.anchor_decode(input_, 3, slot));

    const double nan = std::numeric_limits<double>::quiet_NaN();
    ASSERT_NO_FATAL_FAILURE(
        run({0, 0, 0, 0, 0.5, 0.25, 1, 0.5, 0, 0, 0, 0, 1, nan, 1, 0.5}));

    const std::vector<double> best = read(found.best);
    ASSERT_EQ(best.size(), 2u);
    EXPECT_EQ(best[0], 0.5);
    EXPECT_TRUE(std::isnan(best[1]));
}

/** @brief Tests that ties at the cut go to the lowest positions and a NaN ranks first. */
TEST_F(Medium_DetectionDecode, TopRowsTakesTheLowestPositionsOfATieAndRanksANaNFirst)
{
    input_ = builder_.input(Shape{3, 5}, "values");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID positions, builder_.top_rows(input_, 3));

    const double nan = std::numeric_limits<double>::quiet_NaN();
    ASSERT_NO_FATAL_FAILURE(run({1, 2, 2, 9, 2, -5, -1, -3, -2, -4, 0.0, -0.0, nan, -1, 0.0}));

    EXPECT_EQ(graph_.value(positions).dtype, DType::Int64);
    EXPECT_EQ(read(positions), (std::vector<double>{1, 2, 3, 6, 7, 8, 10, 11, 12}));
}

/** @brief Tests rows longer than a work-group, with many ties, against a full sort. */
TEST_F(Medium_DetectionDecode, TopRowsOfALongRowEqualsAStableSort)
{
    constexpr std::size_t K_COLUMNS = 1000;
    constexpr std::size_t K_KEPT = 300;
    input_ = builder_.input(Shape{1, K_COLUMNS}, "values");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID positions, builder_.top_rows(input_, K_KEPT));
    std::vector<double> values(K_COLUMNS);
    for (std::size_t at = 0; at < K_COLUMNS; ++at)
        values[at] = static_cast<double>((at * 37) % 101) - 50.0;

    ASSERT_NO_FATAL_FAILURE(run(values));

    EXPECT_EQ(read(positions), sorted_choice(values, K_KEPT));
}
