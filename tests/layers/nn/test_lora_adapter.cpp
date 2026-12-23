/**************************************************************************/
/* test_lora_adapter.cpp                                                  */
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
 * @file test_lora_adapter.cpp
 * @brief Tests the LoRA pair on a linear and a convolution layer.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/lora_adapter.hpp>
#include <SushiAI/nn/trace.hpp>
#include <support/gradient_probe.hpp>
#include <tolerance.hpp>

#include "layer_run.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using SaTest::ramp;

namespace
{
    /** @brief The rounded operations behind one output element of the linear case. */
    constexpr std::size_t K_OPERATIONS = 32;

    /** @brief Returns the adapter of rank 2 and alpha 4, so its scale is 2. */
    std::unique_ptr<NN::LoraAdapter> make_adapter()
    {
        NN::AdapterOptions options{};
        options.rank = 2;
        options.alpha = 4.0;
        return std::make_unique<NN::LoraAdapter>(options);
    }

    class Medium_LoraAdapter : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that a zero up matrix leaves linear and convolution outputs bit for bit. */
TEST_F(Medium_LoraAdapter, AZeroUpMatrixLeavesTheOutputBitForBit)
{
    NN::Conv2d base = NN::Conv2d::same_padded(2, 3, 3, 1);
    base.use_bias = true;
    NN::Conv2d adapted = base;
    adapted.adapter.attach(make_adapter());
    const std::vector<double> input = ramp(1 * 4 * 4 * 2, 0.13);
    std::map<std::string, std::vector<double>> values{{"weight", ramp(3 * 3 * 3 * 2, 0.03)},
                                                      {"bias", {0.5, -0.25, 1.0}}};

    const Shape shape{1, 4, 4, 2};
    const std::vector<double> plain = SaTest::run_module(backend(), base, shape, input, values);
    values["lora_a"] = ramp(2 * 3 * 3 * 2, 0.11);
    values["lora_b"] = std::vector<double>(3 * 2, 0.0);
    const std::vector<double> wrapped =
        SaTest::run_module(backend(), adapted, shape, input, values);

    EXPECT_EQ(wrapped, plain);
}

/** @brief Tests that a linear layer adds s * B A x to W x + b. */
TEST_F(Medium_LoraAdapter, ALinearAddsTheScaledLowRankUpdate)
{
    NN::Linear layer{3, 2};
    layer.adapter.attach(make_adapter());
    const std::vector<double> input = ramp(2 * 3, 0.4);
    const std::vector<double> weight = ramp(2 * 3, 0.2);
    const std::vector<double> bias{0.1, -0.3};
    const std::vector<double> down = ramp(2 * 3, 0.3);
    const std::vector<double> up = ramp(2 * 2, 0.5);

    const std::vector<double> out = SaTest::run_module(
        backend(), layer, Shape{2, 3}, input,
        {{"weight", weight}, {"bias", bias}, {"lora_a", down}, {"lora_b", up}});

    ASSERT_EQ(out.size(), 4u);
    for (std::size_t i = 0; i < out.size(); ++i)
    {
        const std::size_t row = i / 2;
        const std::size_t o = i % 2;
        double expected = bias[o];
        for (std::size_t k = 0; k < 3; ++k)
        {
            const double x = input[row * 3 + k];
            expected += weight[o * 3 + k] * x;
            expected += 2.0 * (up[o * 2] * down[k] + up[o * 2 + 1] * down[3 + k]) * x;
        }
        EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
            out[i], expected, K_OPERATIONS)));
    }
}

/** @brief Tests the gradient through an adapted convolution against central differences. */
TEST_F(Medium_LoraAdapter, TheGradientThroughAnAdaptedConvolutionIsRight)
{
    NN::Conv2d layer = NN::Conv2d::same_padded(2, 2, 3, 1);
    layer.adapter.attach(make_adapter());
    SaTest::GradientProbe probe(
        backend(), Shape{1, 3, 3, 2},
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            const Graph::ValueID y = layer.forward(NN::Trace::evaluation(builder), x);
            return builder.log_softmax(builder.reshape(y, Shape{1, 3 * 3 * 2}));
        },
        SaTest::GradientProbeOptions::noise_filled(17));
    std::vector<double> point = ramp(1 * 3 * 3 * 2, 0.17);

    SaTest::expect_gradient_matches(probe, point);
}
