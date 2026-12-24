/**************************************************************************/
/* test_box_overlap_graph.cpp                                             */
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
 * @file test_box_overlap_graph.cpp
 * @brief Tests the IoU the overlap graph computes against boxes worked by hand.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/vision/training/box_overlap_graph.hpp>

#include <tolerance.hpp>

using namespace SushiAI;
using Graph::CompiledStep;
using Graph::GraphBuilder;
using Graph::TensorPool;
using Graph::ValueID;
using Vision::Training::BoxOverlap;
using Vision::Training::emit_box_overlap;
using Vision::Training::split_box_corners;
// SaTest stays reachable inside a TEST_F body; see tests/vision/training/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Bounds the error of a float32 IoU: 256 times the float unit roundoff. */
    constexpr double K_TOLERANCE = 256.0 * TestSupport::unit_roundoff<float>();

    class Medium_BoxOverlapGraph : public SaTest::EngineTest
    {
        protected:
            /** @brief Runs emit_box_overlap() over corner rows and returns IoU then heights. */
            void run(const std::vector<double>& first, const std::vector<double>& second,
                     double epsilon, std::vector<double>& iou, std::vector<double>& height)
            {
                const std::int64_t boxes = static_cast<std::int64_t>(first.size() / 4);
                Graph::Graph graph;
                const GraphBuilder builder(graph);
                const ValueID first_leaf = builder.input(Shape{1, 1, boxes, 4}, "first");
                const ValueID second_leaf = builder.input(Shape{1, 1, boxes, 4}, "second");
                const BoxOverlap overlap =
                    emit_box_overlap(builder, split_box_corners(builder, first_leaf),
                                     split_box_corners(builder, second_leaf), epsilon);
                ASSERT_TRUE(overlap.iou.has_value());

                TensorPool pool(*engine);
                SA_EXPECT_OK(pool.materialise_leaves(graph));
                Result<std::unique_ptr<CompiledStep>> compiled =
                    CompiledStep::compile(backend(), graph, pool);
                SA_EXPECT_OK(compiled);
                ASSERT_TRUE(compiled.has_value());
                const std::unique_ptr<CompiledStep> step = std::move(compiled).value();

                SaTest::write_tensor(pool.tensor(first_leaf), first);
                SaTest::write_tensor(pool.tensor(second_leaf), second);
                SA_EXPECT_OK(step->run());

                iou = SaTest::read_tensor(pool.tensor(overlap.iou.value()));
                height = SaTest::read_tensor(pool.tensor(overlap.height1.value()));
            }
    };
} // namespace

/** @brief Tests that overlapping, equal and disjoint boxes give 1/7, 1 and 0. */
TEST_F(Medium_BoxOverlapGraph, MatchesIouWorkedByHand)
{
    const std::vector<double> first = {0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 1, 1};
    const std::vector<double> second = {1, 1, 3, 3, 0, 0, 2, 2, 2, 2, 3, 3};
    std::vector<double> iou;
    std::vector<double> height;

    run(first, second, 0.0, iou, height);

    ASSERT_EQ(iou.size(), 3u);
    EXPECT_NEAR(iou[0], 1.0 / 7.0, K_TOLERANCE);
    EXPECT_NEAR(iou[1], 1.0, K_TOLERANCE);
    EXPECT_NEAR(iou[2], 0.0, K_TOLERANCE);
}

/** @brief Tests that epsilon pads the heights and the union, and not the intersection. */
TEST_F(Medium_BoxOverlapGraph, AddsEpsilonToTheHeightsAndTheUnion)
{
    const std::vector<double> box = {0, 0, 2, 2};
    std::vector<double> iou;
    std::vector<double> height;

    run(box, box, 1.0, iou, height);

    ASSERT_EQ(iou.size(), 1u);
    EXPECT_NEAR(height.at(0), 3.0, K_TOLERANCE);
    EXPECT_NEAR(iou[0], 4.0 / 9.0, K_TOLERANCE);
}
