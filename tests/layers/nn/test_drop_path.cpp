/**************************************************************************/
/* test_drop_path.cpp                                                     */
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
 * @file test_drop_path.cpp
 * @brief Tests that DropPath drops whole samples in training and nothing in evaluation.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/drop_path.hpp>
#include <SushiAI/nn/trace.hpp>

#include "layer_run.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The samples and the width of every case; enough samples for both outcomes. */
    constexpr std::int64_t K_SAMPLES = 64;
    constexpr std::int64_t K_WIDTH = 3;

    /** @brief Returns K_SAMPLES rows of ones. */
    std::vector<double> ones()
    {
        return std::vector<double>(static_cast<std::size_t>(K_SAMPLES * K_WIDTH), 1.0);
    }

    class Medium_DropPath : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that a sample is dropped or doubled as a whole at rate 0.5. */
TEST_F(Medium_DropPath, DropsOrRescalesAWholeSample)
{
    NN::DropPath layer{0.5};

    const std::vector<double> values = SaTest::run_layer(
        backend(), Shape{K_SAMPLES, K_WIDTH}, ones(),
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return layer.trace_training(
                NN::Trace::training(builder, NN::discard_updates()), x);
        });

    ASSERT_EQ(values.size(), ones().size());
    std::size_t dropped = 0;
    for (std::size_t sample = 0; sample < K_SAMPLES; ++sample)
    {
        const double factor = values[sample * K_WIDTH];
        EXPECT_TRUE(factor == 0.0 || factor == 2.0) << factor;
        dropped += factor == 0.0 ? 1 : 0;
        for (std::size_t c = 1; c < K_WIDTH; ++c)
            EXPECT_EQ(values[sample * K_WIDTH + c], factor);
    }
    EXPECT_GT(dropped, 0u);
    EXPECT_LT(dropped, static_cast<std::size_t>(K_SAMPLES));
}

/** @brief Tests that evaluation and a rate of 0 emit no node and return the input. */
TEST(Small_DropPath, EvaluationAndARateOfZeroPassTheInputThrough)
{
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID x = builder.input(Shape{2, K_WIDTH}, "x");
    NN::DropPath never{0.0};
    NN::DropPath half{0.5};
    const std::size_t before = graph.node_count();

    EXPECT_EQ(half.trace_evaluation(NN::Trace::evaluation(builder), x), x);
    EXPECT_EQ(never.trace_training(NN::Trace::training(builder, NN::discard_updates()), x), x);
    EXPECT_EQ(graph.node_count(), before);
}

/** @brief Tests that a model-file row builds the layer and that a rate of 1 is refused. */
TEST(Small_DropPath, AModelFileRowNeedsARateBelowOne)
{
    SA_EXPECT_OK(
        SaTest::one_row_model("[4]", R"({"type": "droppath", "rate": 0.25})").status());
    SA_EXPECT_FAILURE(
        SaTest::one_row_model("[4]", R"({"type": "droppath", "rate": 1})").status(),
        StatusCode::InvalidDescription, "[0, 1)");
}
