/**************************************************************************/
/* test_rms_norm.cpp                                                      */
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
 * @file test_rms_norm.cpp
 * @brief Tests RMSNorm against the host formula, its gradients and its model-file row.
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
#include <SushiAI/nn/rms_norm.hpp>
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

    /** @brief Rows of different lengths. */
    const std::vector<double> K_INPUT{1.0, -2.0, 3.0, 0.5, 4.0, -0.25};

    /** @brief A gain that is not 1, so it cannot pass for the default. */
    const std::vector<double> K_GAIN{1.5, -0.5, 2.0};

    /** @brief The rounded operations behind one element: squares, sum, root, two products. */
    constexpr std::size_t K_OPERATIONS = 16;

    /** @brief Returns the layer of the cases. */
    NN::RMSNorm make_layer()
    {
        NN::RMSNorm layer{};
        layer.dim = K_DIM;
        return layer;
    }

    class Medium_RMSNorm : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that each row is divided by its root mean square and then scaled. */
TEST_F(Medium_RMSNorm, DividesEachRowByItsRootMeanSquare)
{
    NN::RMSNorm layer = make_layer();

    const std::vector<double> values = SaTest::run_layer(
        backend(), Shape{K_ROWS, K_DIM}, K_INPUT,
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return layer.forward(NN::Trace::evaluation(builder), x);
        },
        [&layer](const Graph::Graph& graph) {
            return SaTest::LeafValues{{layer.weight.id_in(graph), K_GAIN}};
        });

    ASSERT_EQ(values.size(), K_INPUT.size());
    for (std::size_t row = 0; row < K_ROWS; ++row)
    {
        double squares = 0.0;
        for (std::size_t c = 0; c < K_DIM; ++c)
            squares += K_INPUT[row * K_DIM + c] * K_INPUT[row * K_DIM + c];
        const double root = std::sqrt(squares / K_DIM + NN::K_RMS_NORM_EPSILON);

        for (std::size_t c = 0; c < K_DIM; ++c)
        {
            EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
                values[row * K_DIM + c], K_GAIN[c] * K_INPUT[row * K_DIM + c] / root,
                K_OPERATIONS)));
        }
    }
}

/** @brief Tests the gradient of the input against central differences. */
TEST_F(Medium_RMSNorm, TheInputGradientMatchesCentralDifferences)
{
    NN::RMSNorm layer = make_layer();
    SaTest::GradientProbe probe(
        backend(), Shape{K_ROWS, K_DIM},
        [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return builder.log_softmax(layer.forward(NN::Trace::evaluation(builder), x));
        },
        SaTest::GradientProbeOptions::noise_filled(3));
    std::vector<double> point = K_INPUT;

    SaTest::expect_gradient_matches(probe, point);
}

/** @brief Tests that the row of a model file builds a normalisation over the last axis. */
TEST(Small_RMSNorm, AModelFileRowBuildsTheLayer)
{
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelGraph model,
                            SaTest::one_row_model("[2, 4]", R"({"type": "rmsnorm"})"));
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const NN::Trace trace = NN::Trace::evaluation(builder);

    const Graph::ValueID y = model.forward(trace, builder.input(Shape{3, 2, 4}, "x"));

    SA_EXPECT_OK(trace.status());
    EXPECT_EQ(graph.value(y).shape, (Shape{3, 2, 4}));
}

/** @brief Tests that an epsilon of 0 and an unknown key are refused. */
TEST(Small_RMSNorm, RefusesAnEpsilonOfZeroAndAnUnknownKey)
{
    SA_EXPECT_FAILURE(
        SaTest::one_row_model("[4]", R"({"type": "rmsnorm", "rms_epsilon": 0})").status(),
        StatusCode::InvalidDescription, "epsilon");
    SA_EXPECT_FAILURE(
        SaTest::one_row_model("[4]", R"({"type": "rmsnorm", "bias": true})").status(),
        StatusCode::InvalidDescription, "bias");
}
