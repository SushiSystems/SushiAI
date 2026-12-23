/**************************************************************************/
/* test_gated_feed_forward.cpp                                            */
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
 * @file test_gated_feed_forward.cpp
 * @brief Tests GatedFeedForward against the host formula, its gradient and its model-file row.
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
#include <SushiAI/nn/gated_feed_forward.hpp>
#include <SushiAI/nn/trace.hpp>
#include <support/gradient_probe.hpp>
#include <tolerance.hpp>

#include "layer_run.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The rows, the width and the hidden width of the case. */
    constexpr std::int64_t K_ROWS = 2;
    constexpr std::int64_t K_DIM = 2;
    constexpr std::int64_t K_HIDDEN = 3;

    /** @brief The rounded operations behind one output element. */
    constexpr std::size_t K_OPERATIONS = 48;

    /** @brief The input and the [out, in] weights of the three layers, biases after them. */
    const std::vector<double> K_INPUT{1.0, -0.5, 0.25, 2.0};
    const std::vector<double> K_GATE{0.5, 1.0, -1.0, 0.25, 0.75, -0.5};
    const std::vector<double> K_UP{1.0, 0.0, 0.5, -0.5, -1.0, 1.0};
    const std::vector<double> K_DOWN{1.0, 2.0, -1.0, 0.5, -0.5, 1.5};
    const std::vector<double> K_GATE_BIAS{0.1, -0.2, 0.3};
    const std::vector<double> K_UP_BIAS{-0.1, 0.2, 0.4};
    const std::vector<double> K_DOWN_BIAS{0.05, -0.05};

    /** @brief Returns row @p row of @p x through the [out, K_DIM] weight plus @p bias. */
    double affine(const std::vector<double>& weight, const std::vector<double>& bias,
                  std::size_t row, std::size_t out)
    {
        return weight[out * K_DIM] * K_INPUT[row * K_DIM] +
               weight[out * K_DIM + 1] * K_INPUT[row * K_DIM + 1] + bias[out];
    }

    class Medium_GatedFeedForward : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that the output is down(silu(gate(x)) * up(x)). */
TEST_F(Medium_GatedFeedForward, ComputesTheGatedProduct)
{
    NN::GatedFeedForward block(K_DIM, K_HIDDEN, true);

    const std::vector<double> values = SaTest::run_layer(
        backend(), Shape{K_ROWS, 1, K_DIM}, K_INPUT,
        [&block](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return block.forward(NN::Trace::evaluation(builder), x);
        },
        [&block](const Graph::Graph& graph) {
            return SaTest::LeafValues{
                {block.gate.weight.id_in(graph), K_GATE},
                {block.gate.bias.id_in(graph), K_GATE_BIAS},
                {block.up.weight.id_in(graph), K_UP},
                {block.up.bias.id_in(graph), K_UP_BIAS},
                {block.down.weight.id_in(graph), K_DOWN},
                {block.down.bias.id_in(graph), K_DOWN_BIAS}};
        });

    ASSERT_EQ(values.size(), static_cast<std::size_t>(K_ROWS * K_DIM));
    for (std::size_t row = 0; row < K_ROWS; ++row)
    {
        for (std::size_t out = 0; out < K_DIM; ++out)
        {
            double expected = K_DOWN_BIAS[out];
            for (std::size_t h = 0; h < K_HIDDEN; ++h)
            {
                const double gate = affine(K_GATE, K_GATE_BIAS, row, h);
                const double active = gate / (1.0 + std::exp(-gate));
                expected += K_DOWN[out * K_HIDDEN + h] * active *
                            affine(K_UP, K_UP_BIAS, row, h);
            }
            EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
                values[row * K_DIM + out], expected, K_OPERATIONS)));
        }
    }
}

/** @brief Tests the gradient of the input against central differences. */
TEST_F(Medium_GatedFeedForward, TheInputGradientMatchesCentralDifferences)
{
    NN::GatedFeedForward block(K_DIM, K_HIDDEN, true);
    block.activation = NN::GateActivation::GELU;
    SaTest::GradientProbe probe(
        backend(), Shape{K_ROWS, K_DIM},
        [&block](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return builder.log_softmax(block.forward(NN::Trace::evaluation(builder), x));
        },
        SaTest::GradientProbeOptions::noise_filled(13));
    std::vector<double> point = K_INPUT;

    SaTest::expect_gradient_matches(probe, point);
}

/** @brief Tests that a model-file row builds the block and refuses another activation. */
TEST(Small_GatedFeedForward, AModelFileRowNamesItsGate)
{
    SA_EXPECT_OK(SaTest::one_row_model(
                     "[4]", R"({"type": "gated_ffn", "hidden": 6, "activation": "gelu",
                                "use_bias": false})")
                     .status());
    SA_EXPECT_FAILURE(SaTest::one_row_model(
                          "[4]", R"({"type": "gated_ffn", "hidden": 6, "activation": "relu"})")
                          .status(),
                      StatusCode::InvalidDescription, "silu");
}
