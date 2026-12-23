/**************************************************************************/
/* test_layer_scale.cpp                                                   */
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
 * @file test_layer_scale.cpp
 * @brief Tests LayerScale's product, gradient, starting value and model-file row.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/layer_scale.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/trace.hpp>
#include <support/gradient_probe.hpp>
#include <tolerance.hpp>

#include "layer_run.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The rows and the width of every case. */
    constexpr std::int64_t K_ROWS = 2;
    constexpr std::int64_t K_DIM = 3;

    /** @brief The input rows. */
    const std::vector<double> K_INPUT{1.0, -2.0, 3.0, 0.5, 4.0, -0.25};

    /** @brief The gains. */
    const std::vector<double> K_GAIN{0.5, -3.0, 2.0};

    class Medium_LayerScale : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that each column is multiplied by its own gain. */
TEST_F(Medium_LayerScale, MultipliesEachChannelByItsGain)
{
    NN::LayerScale layer{};
    layer.dim = K_DIM;

    const std::vector<double> values = SaTest::run_layer(
        backend(), Shape{K_ROWS, K_DIM}, K_INPUT,
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return layer.forward(NN::Trace::evaluation(builder), x);
        },
        [&layer](const Graph::Graph& graph) {
            return SaTest::LeafValues{{layer.weight.id_in(graph), K_GAIN}};
        });

    ASSERT_EQ(values.size(), K_INPUT.size());
    for (std::size_t i = 0; i < values.size(); ++i)
        EXPECT_DOUBLE_EQ(values[i], K_INPUT[i] * K_GAIN[i % K_DIM]);
}

/** @brief Tests the gradient of the input against central differences. */
TEST_F(Medium_LayerScale, TheInputGradientMatchesCentralDifferences)
{
    NN::LayerScale layer{};
    layer.dim = K_DIM;
    SaTest::GradientProbe probe(
        backend(), Shape{K_ROWS, K_DIM},
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return builder.log_softmax(layer.forward(NN::Trace::evaluation(builder), x));
        },
        SaTest::GradientProbeOptions::noise_filled(7));
    std::vector<double> point = K_INPUT;

    SaTest::expect_gradient_matches(probe, point);
}

/** @brief Tests that a row's gain starts at init_value and takes no weight decay. */
TEST(Small_LayerScale, AModelFileRowStartsTheGainAtInitValue)
{
    NN::LayerScale layer{};
    layer.dim = K_DIM;
    layer.init_value = 0.125;
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    static_cast<void>(layer.forward(NN::Trace::evaluation(builder),
                                    builder.input(Shape{K_ROWS, K_DIM}, "x")));

    EXPECT_EQ(layer.weight.role(), NN::ParameterRole::Scale);
    EXPECT_EQ(layer.weight.init().kind, NN::ParameterInit::Kind::Constant);
    EXPECT_EQ(layer.weight.init().constant, 0.125);
    SA_EXPECT_OK(SaTest::one_row_model("[4]", R"({"type": "layerscale", "init_value": 0.1})")
                     .status());
}
