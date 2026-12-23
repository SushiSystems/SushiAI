/**************************************************************************/
/* test_group_norm.cpp                                                    */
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
 * @file test_group_norm.cpp
 * @brief Tests GroupNorm against the host formula, its gradients and its model-file row.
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
#include <SushiAI/nn/group_norm.hpp>
#include <SushiAI/nn/trace.hpp>
#include <support/gradient_probe.hpp>
#include <tolerance.hpp>

#include "layer_run.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The samples, positions, channels and groups of every case. */
    constexpr std::int64_t K_SAMPLES = 2;
    constexpr std::int64_t K_POSITIONS = 3;
    constexpr std::int64_t K_CHANNELS = 4;
    constexpr std::int64_t K_GROUPS = 2;

    /** @brief Two samples of three positions of four channels. */
    const std::vector<double> K_INPUT{0.5,  -1.0, 2.0, 0.0,  1.5, 3.0,  -2.0, 1.0,
                                      -0.5, 0.25, 4.0, -3.0, 2.5, -1.5, 0.75, 5.0,
                                      1.0,  1.25, -4.0, 2.0, 0.1, -0.2, 0.3,  -0.4};

    /** @brief A gain and a shift that are not the defaults. */
    const std::vector<double> K_GAIN{1.5, -1.0, 0.5, 2.0};
    const std::vector<double> K_SHIFT{0.25, 0.0, -1.0, 3.0};

    /** @brief The rounded operations behind one element of a group of six values. */
    constexpr std::size_t K_OPERATIONS = 64;

    /** @brief Returns the layer of the cases. */
    NN::GroupNorm make_layer()
    {
        NN::GroupNorm layer{};
        layer.channels = K_CHANNELS;
        layer.groups = K_GROUPS;
        return layer;
    }

    /** @brief Returns the normalised, scaled and shifted input, computed on the host. */
    std::vector<double> normalised_on_host()
    {
        const std::size_t width = K_CHANNELS / K_GROUPS;
        std::vector<double> out(K_INPUT.size());
        for (std::size_t n = 0; n < K_SAMPLES; ++n)
        {
            for (std::size_t g = 0; g < K_GROUPS; ++g)
            {
                double sum = 0.0;
                double squares = 0.0;
                for (std::size_t p = 0; p < K_POSITIONS; ++p)
                {
                    for (std::size_t c = g * width; c < (g + 1) * width; ++c)
                    {
                        const double v = K_INPUT[(n * K_POSITIONS + p) * K_CHANNELS + c];
                        sum += v;
                        squares += v * v;
                    }
                }
                const double count = static_cast<double>(K_POSITIONS * width);
                const double mean = sum / count;
                const double deviation =
                    std::sqrt(squares / count - mean * mean + NN::K_GROUP_NORM_EPSILON);
                for (std::size_t p = 0; p < K_POSITIONS; ++p)
                {
                    for (std::size_t c = g * width; c < (g + 1) * width; ++c)
                    {
                        const std::size_t at = (n * K_POSITIONS + p) * K_CHANNELS + c;
                        out[at] = K_GAIN[c] * (K_INPUT[at] - mean) / deviation + K_SHIFT[c];
                    }
                }
            }
        }

        return out;
    }

    class Medium_GroupNorm : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that each group of each sample is normalised on its own. */
TEST_F(Medium_GroupNorm, NormalisesEachGroupOfEachSample)
{
    NN::GroupNorm layer = make_layer();

    const std::vector<double> values = SaTest::run_layer(
        backend(), Shape{K_SAMPLES, K_POSITIONS, K_CHANNELS}, K_INPUT,
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return layer.forward(NN::Trace::evaluation(builder), x);
        },
        [&layer](const Graph::Graph& graph) {
            return SaTest::LeafValues{{layer.weight.id_in(graph), K_GAIN},
                                      {layer.bias.id_in(graph), K_SHIFT}};
        });

    const std::vector<double> expected = normalised_on_host();
    ASSERT_EQ(values.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
            values[i], expected[i], K_OPERATIONS)));
    }
}

/** @brief Tests the gradient of the input against central differences. */
TEST_F(Medium_GroupNorm, TheInputGradientMatchesCentralDifferences)
{
    NN::GroupNorm layer = make_layer();
    SaTest::GradientProbe probe(
        backend(), Shape{K_SAMPLES, K_POSITIONS, K_CHANNELS},
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            const Graph::ValueID y = layer.forward(NN::Trace::evaluation(builder), x);
            return builder.log_softmax(
                builder.reshape(y, Shape{K_SAMPLES, K_POSITIONS * K_CHANNELS}));
        },
        SaTest::GradientProbeOptions::noise_filled(5));
    std::vector<double> point = K_INPUT;

    SaTest::expect_gradient_matches(probe, point);
}

/** @brief Tests that the row of a model file builds a normalisation of a feature map. */
TEST(Small_GroupNorm, AModelFileRowBuildsTheLayer)
{
    SA_ASSERT_OK_AND_ASSIGN(
        NN::ModelGraph model,
        SaTest::one_row_model("[2, 2, 4]", R"({"type": "groupnorm", "groups": 2})"));
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const NN::Trace trace = NN::Trace::evaluation(builder);

    const Graph::ValueID y = model.forward(trace, builder.input(Shape{3, 2, 2, 4}, "x"));

    SA_EXPECT_OK(trace.status());
    EXPECT_EQ(graph.value(y).shape, (Shape{3, 2, 2, 4}));
}

/** @brief Tests that groups which do not divide the channels are refused. */
TEST(Small_GroupNorm, RefusesGroupsThatDoNotDivideTheChannels)
{
    SA_EXPECT_FAILURE(
        SaTest::one_row_model("[4]", R"({"type": "groupnorm", "groups": 3})").status(),
        StatusCode::InvalidDescription, "divide");
}
