/**************************************************************************/
/* test_standardization.cpp                                        */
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
 * @file test_standardization.cpp
 * @brief Tests Conv2d's weight standardisation on the plain and the depthwise path.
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
#include <SushiAI/nn/conv2d.hpp>
#include <tolerance.hpp>

#include "../layer_run.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The epsilon added to a filter's variance. */
    constexpr double K_EPSILON = 1e-5;

    /** @brief The rounded operations behind one output of a two-tap filter. */
    constexpr std::size_t K_OPERATIONS = 32;

    /** @brief Returns @p values at zero mean and unit deviation. */
    std::vector<double> standardised(const std::vector<double>& values)
    {
        double mean = 0.0;
        for (const double value : values)
            mean += value / static_cast<double>(values.size());
        double variance = 0.0;
        for (const double value : values)
            variance += (value - mean) * (value - mean) / static_cast<double>(values.size());

        std::vector<double> out;
        for (const double value : values)
            out.push_back((value - mean) / std::sqrt(variance + K_EPSILON));

        return out;
    }

    /** @brief Returns a bias-free standardised 1x1 convolution of 2 to @p out channels. */
    NN::Conv2d make_pointwise(std::int64_t out)
    {
        NN::Conv2d layer{};
        layer.in_channels = 2;
        layer.out_channels = out;
        layer.use_bias = false;
        layer.weight_standardization = true;
        return layer;
    }

    class Medium_Conv2dStandardization : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that each output filter is standardised over its own inputs. */
TEST_F(Medium_Conv2dStandardization, StandardisesEachOutputFilter)
{
    NN::Conv2d layer = make_pointwise(3);
    const std::vector<double> input{1.0, 2.0, -3.0, 0.5};
    const std::vector<std::vector<double>> filters{{1.0, 3.0}, {4.0, -1.0}, {0.0, 2.0}};

    const std::vector<double> values = SaTest::run_layer(
        backend(), Shape{2, 1, 1, 2}, input,
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return layer.forward(builder, x).value();
        },
        [&layer](const Graph::Graph& graph) {
            return SaTest::LeafValues{{layer.weight.id_in(graph), {1.0, 3.0, 4.0, -1.0, 0.0, 2.0}}};
        });

    ASSERT_EQ(values.size(), 6u);
    for (std::size_t sample = 0; sample < 2; ++sample)
    {
        for (std::size_t o = 0; o < 3; ++o)
        {
            const std::vector<double> w = standardised(filters[o]);
            const double expected = input[sample * 2] * w[0] + input[sample * 2 + 1] * w[1];
            EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
                values[sample * 3 + o], expected, K_OPERATIONS)));
        }
    }
}

/** @brief Tests that a depthwise layer standardises the taps of each channel. */
TEST_F(Medium_Conv2dStandardization, StandardisesEachDepthwiseChannel)
{
    NN::Conv2d layer = make_pointwise(2);
    layer.groups = 2;
    layer.geometry.kernel_w = 2;
    const std::vector<double> input{1.0, -2.0, 3.0, 0.5, 4.0, 5.0};
    const std::vector<double> taps{1.0, 6.0, 3.0, 2.0};

    const std::vector<double> values = SaTest::run_layer(
        backend(), Shape{1, 1, 3, 2}, input,
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return layer.forward(builder, x).value();
        },
        [&layer, &taps](const Graph::Graph& graph) {
            return SaTest::LeafValues{{layer.weight.id_in(graph), taps}};
        });

    ASSERT_EQ(values.size(), 4u);
    for (std::size_t c = 0; c < 2; ++c)
    {
        const std::vector<double> w = standardised({taps[c], taps[2 + c]});
        for (std::size_t x = 0; x < 2; ++x)
        {
            const double expected = input[x * 2 + c] * w[0] + input[(x + 1) * 2 + c] * w[1];
            EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
                values[x * 2 + c], expected, K_OPERATIONS)));
        }
    }
}

/** @brief Tests that a model-file row states the standardisation. */
TEST(Small_Conv2dStandardization, AModelFileRowStatesIt)
{
    SA_EXPECT_OK(SaTest::one_row_model(
                     "[4, 4, 2]",
                     R"({"type": "conv2d", "filters": 3, "kernel": 3, "weight_standardization": true})")
                     .status());
}
