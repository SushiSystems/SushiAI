/**************************************************************************/
/* test_vit_block.cpp                                                     */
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
 * @file test_vit_block.cpp
 * @brief Tests ViTBlock's residual branches, its row and its gradient.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/nn/host_table.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/vision/blocks/vit_block.hpp>
#include <support/gradient_probe.hpp>
#include "host_state_support.hpp"

using namespace SushiAI;
using Vision::Blocks::ViTBlock;
using Vision::Blocks::ViTBlockOptions;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Describes a block of four channels in one head, over four patch tokens. */
    ViTBlockOptions small_block()
    {
        ViTBlockOptions options;
        options.dim = 4;
        options.heads = 1;
        options.hidden = 6;
        options.layer_scale = 1.0;

        return options;
    }

    class Medium_BlockViT : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that zero LayerScale gains on both branches leave the input. */
TEST(Small_BlockViT, AZeroLayerScaleReturnsTheInput)
{
    ViTBlock block(small_block());
    const std::vector<double> x = SaTest::ramp(4 * 4);

    const std::vector<double> y = SaTest::evaluate_module(
        block, Shape{1, 4, 4}, x, [](const std::string& name, const Shape& shape) {
            const bool gain = SaTest::ends_with(name, "ls1.weight") ||
                              SaTest::ends_with(name, "ls2.weight");
            return SaTest::filled(shape, gain ? 0.0 : 0.3);
        });

    EXPECT_EQ(y, x);
}

/** @brief Tests that the block keeps the token sequence's shape. */
TEST(Small_BlockViT, OutputShapeIsTheInputShape)
{
    const ViTBlock block(small_block());

    EXPECT_EQ(block.output_shape(Shape{4, 4}).value(), (Shape{4, 4}));
}

/** @brief Tests that a row whose tokens fill no grid is refused when it turns by position. */
TEST(Small_BlockViT, TheFactoryRefusesAGridThatDoesNotFill)
{
    const std::vector<Shape> inputs = {Shape{3, 8}};

    SA_EXPECT_FAILURE(Vision::Blocks::make_vit_block_node(
                          NN::ShapeSpan(inputs.data(), inputs.size()),
                          SaTest::attributes_from(R"({"heads": 2})"), "layer 1 'vit_block'")
                          .status(),
                      StatusCode::InvalidDescription, "do not fill a grid");
}

/** @brief Tests the gradient of the tokens through attention, positions and the MLP. */
TEST_F(Medium_BlockViT, TheInputGradientMatchesCentralDifferences)
{
    ViTBlock block(small_block());
    NN::HostTableList tables;
    SaTest::GradientProbe probe(
        backend(), Shape{1, 16},
        [&block, &tables](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            NN::Trace trace = NN::Trace::evaluation(builder);
            trace.collect_tables(tables);
            const Graph::ValueID tokens = builder.reshape(x, Shape{1, 4, 4}).value();
            const Graph::ValueID y = block.forward(trace, tokens);
            return builder.log_softmax(builder.reshape(y, Shape{1, 16}).value());
        },
        SaTest::GradientProbeOptions::noise_filled(17));
    for (const NN::HostTable& table : tables.tables())
        probe.fill(table.leaf, table.values);
    std::vector<double> point = SaTest::ramp(16);
    for (double& value : point)
        value *= 0.05;

    SaTest::expect_gradient_matches(probe, point);
}
