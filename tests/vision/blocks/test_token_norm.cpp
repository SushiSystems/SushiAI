/**************************************************************************/
/* test_token_norm.cpp                                                    */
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
 * @file test_token_norm.cpp
 * @brief Tests that TokenNorm holds only the parameters of the kind it runs.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/vision/blocks/token_norm.hpp>

using namespace SushiAI;
using Vision::Blocks::TokenNorm;
using Vision::Blocks::TokenNormKind;

namespace
{
    /** @brief Traces @p norm over [1, 3, 4] tokens and lists its parameter names. */
    std::vector<std::string> names_after_trace(TokenNorm& norm)
    {
        Graph::Graph graph;
        const Graph::GraphBuilder builder(graph);
        const Graph::ValueID x = builder.input(Shape{1, 3, 4}, "x");
        NN::BufferUpdateList updates;
        const NN::Trace trace = NN::Trace::training(builder, updates);

        EXPECT_EQ(graph.value(norm.forward(trace, x)).shape, (Shape{1, 3, 4}));
        std::vector<std::string> names;
        NN::for_each_parameter(norm, [&names](const std::string& name, NN::Parameter&)
        {
            names.push_back(name);
        });

        return names;
    }
} // namespace

/** @brief Tests that the layer kind holds a gain and a bias and no RMS gain. */
TEST(Small_BlockTokenNorm, ALayerKindHoldsAGainAndABias)
{
    TokenNorm norm(4, TokenNormKind::Layer);

    EXPECT_EQ(names_after_trace(norm),
              (std::vector<std::string>{"layer.weight", "layer.bias"}));
}

/** @brief Tests that the RMS kind holds only its gain. */
TEST(Small_BlockTokenNorm, AnRmsKindHoldsOnlyAGain)
{
    TokenNorm norm(4, TokenNormKind::Rms);

    EXPECT_EQ(names_after_trace(norm), (std::vector<std::string>{"rms.weight"}));
}
