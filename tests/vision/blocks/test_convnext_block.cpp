/**************************************************************************/
/* test_convnext_block.cpp                                                */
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
 * @file test_convnext_block.cpp
 * @brief Tests ConvNeXtBlock's residual, its state names, its row and its gradient.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/vision/blocks/convnext_block.hpp>
#include <support/gradient_probe.hpp>
#include "host_state_support.hpp"

using namespace SushiAI;
using Vision::Blocks::ConvNeXtBlock;
using Vision::Blocks::ConvNeXtBlockOptions;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Describes a block of two channels with a 3x3 window and GRN. */
    ConvNeXtBlockOptions small_block()
    {
        ConvNeXtBlockOptions options;
        options.channels = 2;
        options.hidden = 4;
        options.kernel = 3;
        options.response_norm = true;

        return options;
    }

    class Medium_BlockConvNeXt : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that a zero LayerScale leaves the input. */
TEST(Small_BlockConvNeXt, AZeroLayerScaleReturnsTheInput)
{
    ConvNeXtBlock block(small_block());
    const std::vector<double> x = SaTest::ramp(3 * 3 * 2);

    const std::vector<double> y = SaTest::evaluate_module(
        block, Shape{1, 3, 3, 2}, x, [](const std::string& name, const Shape& shape) {
            return SaTest::filled(shape, SaTest::ends_with(name, "gamma.weight") ? 0.0 : 0.5);
        });

    EXPECT_EQ(y, x);
}

/** @brief Tests that the depthwise filters hold one channel and the sample shape is kept. */
TEST(Small_BlockConvNeXt, TheFiltersAreDepthwise)
{
    ConvNeXtBlock block(small_block());
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID x = builder.input(Shape{1, 3, 3, 2}, "x");

    const Graph::ValueID y = block.forward(NN::Trace::evaluation(builder), x);

    EXPECT_EQ(graph.value(y).shape, (Shape{1, 3, 3, 2}));
    EXPECT_EQ(block.dwconv.weight.shape(), (Shape{3, 3, 2}));
}

/** @brief Tests that an even window is refused by the row. */
TEST(Small_BlockConvNeXt, TheFactoryRefusesAnEvenWindow)
{
    const std::vector<Shape> inputs = {Shape{8, 8, 4}};

    SA_EXPECT_FAILURE(
        Vision::Blocks::make_convnext_block_node(
            NN::ShapeSpan(inputs.data(), inputs.size()),
            SaTest::attributes_from(R"({"kernel": 4})"), "layer 0 'convnext_block'")
            .status(),
        StatusCode::InvalidDescription, "'kernel'", "odd");
}

/** @brief Tests the gradient of the map through the block with GRN. */
TEST_F(Medium_BlockConvNeXt, TheInputGradientMatchesCentralDifferences)
{
    ConvNeXtBlockOptions options = small_block();
    options.layer_scale = 1.0;
    ConvNeXtBlock block(options);
    SaTest::GradientProbe probe(
        backend(), Shape{1, 18},
        [&block](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            const Graph::ValueID map = builder.reshape(x, Shape{1, 3, 3, 2}).value();
            const Graph::ValueID y = block.forward(NN::Trace::evaluation(builder), map);
            return builder.log_softmax(builder.reshape(y, Shape{1, 18}).value());
        },
        SaTest::GradientProbeOptions::noise_filled(31));
    std::vector<double> point = SaTest::ramp(18);
    for (double& value : point)
        value *= 0.05;

    SaTest::expect_gradient_matches(probe, point);
}
