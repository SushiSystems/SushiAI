/**************************************************************************/
/* test_conv_transpose2d.cpp                                              */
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
 * @file test_conv_transpose2d.cpp
 * @brief Tests ConvTranspose2d against a host loop, its gradient and its model-file row.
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
#include <SushiAI/nn/conv_transpose2d.hpp>
#include <support/gradient_probe.hpp>
#include <tolerance.hpp>

#include "layer_run.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The extents of the case: two maps in, two out, a 3x3 window at stride 2. */
    constexpr std::int64_t K_HEIGHT = 2;
    constexpr std::int64_t K_WIDTH = 3;
    constexpr std::int64_t K_IN = 2;
    constexpr std::int64_t K_OUT = 2;
    constexpr std::int64_t K_KERNEL = 3;
    constexpr std::int64_t K_STRIDE = 2;
    constexpr std::int64_t K_PAD = 1;
    constexpr std::int64_t K_EXTRA = 1;
    constexpr std::int64_t K_OUT_HEIGHT = 4;
    constexpr std::int64_t K_OUT_WIDTH = 6;

    /** @brief The rounded operations behind one output element summing four windows. */
    constexpr std::size_t K_OPERATIONS = 64;

    /** @brief Returns the layer of the case. */
    NN::ConvTranspose2d make_layer()
    {
        NN::ConvTranspose2d layer{};
        layer.in_channels = K_IN;
        layer.out_channels = K_OUT;
        layer.geometry.kernel_h = layer.geometry.kernel_w = K_KERNEL;
        layer.geometry.stride_h = layer.geometry.stride_w = K_STRIDE;
        layer.geometry.pad_top = layer.geometry.pad_left = K_PAD;
        layer.output_padding_h = layer.output_padding_w = K_EXTRA;
        return layer;
    }

    /** @brief Returns @p count values that all differ. */
    std::vector<double> ramp(std::int64_t count, double step)
    {
        std::vector<double> values;
        for (std::int64_t i = 0; i < count; ++i)
            values.push_back(step * static_cast<double>(i) - 1.0);

        return values;
    }

    /** @brief Returns the transposed convolution of one sample, computed by spreading. */
    std::vector<double> spread_on_host(const std::vector<double>& input,
                                       const std::vector<double>& weight,
                                       const std::vector<double>& bias)
    {
        std::vector<double> out(static_cast<std::size_t>(K_OUT_HEIGHT * K_OUT_WIDTH * K_OUT));
        for (std::size_t i = 0; i < out.size(); ++i)
            out[i] = bias[i % K_OUT];

        for (std::int64_t i = 0; i < K_HEIGHT * K_WIDTH * K_IN; ++i)
        {
            const std::int64_t y = i / (K_WIDTH * K_IN);
            const std::int64_t x = i / K_IN % K_WIDTH;
            const std::int64_t c = i % K_IN;
            for (std::int64_t tap = 0; tap < K_KERNEL * K_KERNEL * K_OUT; ++tap)
            {
                const std::int64_t row = y * K_STRIDE + tap / (K_KERNEL * K_OUT) - K_PAD;
                const std::int64_t column = x * K_STRIDE + tap / K_OUT % K_KERNEL - K_PAD;
                if (row < 0 || row >= K_OUT_HEIGHT || column < 0 || column >= K_OUT_WIDTH)
                    continue;

                out[static_cast<std::size_t>((row * K_OUT_WIDTH + column) * K_OUT + tap % K_OUT)] +=
                    input[static_cast<std::size_t>(i)] *
                    weight[static_cast<std::size_t>(c * K_KERNEL * K_KERNEL * K_OUT + tap)];
            }
        }

        return out;
    }

    class Medium_ConvTranspose2d : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that every input pixel is spread over its window and the overlaps summed. */
TEST_F(Medium_ConvTranspose2d, SpreadsEachPixelOverItsWindow)
{
    NN::ConvTranspose2d layer = make_layer();
    const std::vector<double> input = ramp(K_HEIGHT * K_WIDTH * K_IN, 0.3);
    const std::vector<double> weight = ramp(K_IN * K_KERNEL * K_KERNEL * K_OUT, 0.07);
    const std::vector<double> bias{0.5, -2.0};

    const std::vector<double> values = SaTest::run_layer(
        backend(), Shape{1, K_HEIGHT, K_WIDTH, K_IN}, input,
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return layer.forward(builder, x).value();
        },
        [&](const Graph::Graph& graph) {
            return SaTest::LeafValues{{layer.weight.id_in(graph), weight},
                                      {layer.bias.id_in(graph), bias}};
        });

    const std::vector<double> expected = spread_on_host(input, weight, bias);
    ASSERT_EQ(values.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
            values[i], expected[i], K_OPERATIONS)));
    }
}

/** @brief Tests the gradient of the input against central differences. */
TEST_F(Medium_ConvTranspose2d, TheInputGradientMatchesCentralDifferences)
{
    NN::ConvTranspose2d layer = make_layer();
    SaTest::GradientProbe probe(
        backend(), Shape{1, K_HEIGHT, K_WIDTH, K_IN},
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            const Graph::Traced y = layer.forward(builder, x);
            return builder.log_softmax(
                builder.reshape(y, Shape{1, K_OUT_HEIGHT * K_OUT_WIDTH * K_OUT}));
        },
        SaTest::GradientProbeOptions::noise_filled(11));
    std::vector<double> point = ramp(K_HEIGHT * K_WIDTH * K_IN, 0.3);

    SaTest::expect_gradient_matches(probe, point);
}

/** @brief Tests that a model-file row builds the layer and refuses a wide output padding. */
TEST(Small_ConvTranspose2d, AModelFileRowStatesItsOutputPadding)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const NN::ModelGraph model,
        SaTest::one_row_model(
            "[2, 3, 2]",
            R"({"type": "conv_transpose2d", "filters": 2, "kernel": 3, "stride": 2,
                "padding": 1, "output_padding": 1})"));
    EXPECT_EQ(model.size(), 1u);
    SA_EXPECT_FAILURE(
        SaTest::one_row_model(
            "[2, 3, 2]",
            R"({"type": "conv_transpose2d", "filters": 2, "kernel": 3, "output_padding": 1})")
            .status(),
        StatusCode::InvalidDescription, "below the stride");
}
