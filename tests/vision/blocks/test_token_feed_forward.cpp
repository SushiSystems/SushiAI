/**************************************************************************/
/* test_token_feed_forward.cpp                                            */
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
 * @file test_token_feed_forward.cpp
 * @brief Tests the two kinds of TokenFeedForward against the formula and by their state names.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/vision/blocks/token_feed_forward.hpp>
#include "host_state_support.hpp"

using namespace SushiAI;
using Vision::Blocks::TokenFeedForward;
using Vision::Blocks::TokenFeedForwardKind;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Writes identity weights and zero biases. */
    std::vector<double> identity_state(const std::string& name, const Shape& shape)
    {
        if (SaTest::ends_with(name, "bias"))
            return SaTest::filled(shape, 0.0);

        std::vector<double> weight(static_cast<std::size_t>(shape.num_elements()), 0.0);
        for (std::int64_t row = 0; row < shape[0]; ++row)
            weight[static_cast<std::size_t>(row * shape[1] + row)] = 1.0;

        return weight;
    }

    /** @brief Returns the tanh form of GELU the builder emits. */
    double gelu(double x)
    {
        const double scale = std::sqrt(2.0 / std::acos(-1.0));

        return 0.5 * x * (1.0 + std::tanh(scale * (x + 0.044715 * x * x * x)));
    }
} // namespace

/** @brief Tests that identity layers leave GELU of the input. */
TEST(Small_BlockTokenFeedForward, TheGeluKindIsGeluBetweenItsTwoLayers)
{
    TokenFeedForward layer(2, 2, TokenFeedForwardKind::Gelu);
    const std::vector<double> x = {-1.0, 0.5, 2.0, 0.0};

    const std::vector<double> y =
        SaTest::evaluate_module(layer, Shape{1, 2, 2}, x, identity_state);

    ASSERT_EQ(y.size(), x.size());
    for (std::size_t at = 0; at < x.size(); ++at)
        EXPECT_NEAR(y[at], gelu(x[at]), 1e-6);
}

/** @brief Tests that the SwiGLU kind holds the three layers of a gated feed-forward. */
TEST(Small_BlockTokenFeedForward, TheSwiGluKindHoldsAGateAndTwoLayers)
{
    TokenFeedForward layer(4, 6, TokenFeedForwardKind::SwiGlu);
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID x = builder.input(Shape{1, 3, 4}, "x");
    NN::BufferUpdateList updates;

    EXPECT_EQ(graph.value(layer.forward(NN::Trace::training(builder, updates), x)).shape,
              (Shape{1, 3, 4}));

    std::vector<std::string> names;
    NN::for_each_parameter(layer, [&names](const std::string& name, NN::Parameter&)
    {
        names.push_back(name);
    });
    EXPECT_EQ(names, (std::vector<std::string>{"gate.weight", "gate.bias", "up.weight",
                                               "up.bias", "down.weight", "down.bias"}));
}
