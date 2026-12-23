/**************************************************************************/
/* test_squeeze_excite.cpp                                                */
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
 * @file test_squeeze_excite.cpp
 * @brief Tests SqueezeExcite's gate, its shape rule and its gradient.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/vision/blocks/squeeze_excite.hpp>
#include <support/gradient_probe.hpp>
#include "host_state_support.hpp"

using namespace SushiAI;
using Vision::Blocks::SqueezeExcite;
namespace SaTest = SushiAI::Test;

namespace
{
    class Medium_BlockSqueezeExcite : public SaTest::EngineTest {};

    /** @brief Traces @p block over the [1, 2, 2, 2] map @p x holds, as [1, 8] log scores. */
    Graph::ValueID trace_flat(SqueezeExcite& block, const Graph::GraphBuilder& builder,
                              Graph::ValueID x)
    {
        const Graph::ValueID map = builder.reshape(x, Shape{1, 2, 2, 2}).value();
        const Graph::ValueID gated = block.forward(NN::Trace::evaluation(builder), map);

        return builder.log_softmax(builder.reshape(gated, Shape{1, 8}).value()).value();
    }
} // namespace

/** @brief Tests that a zero expansion gates every channel by one half. */
TEST_F(Medium_BlockSqueezeExcite, AZeroExpansionHalvesTheMap)
{
    SqueezeExcite block(2, 1);
    SaTest::GradientProbe probe(
        backend(), Shape{1, 8},
        [&block](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return trace_flat(block, builder, x);
        },
        SaTest::GradientProbeOptions::noise_filled(5));
    probe.fill(block.expand.weight.id_in(probe.graph()), {0.0, 0.0});
    probe.fill(block.expand.bias.id_in(probe.graph()), {0.0, 0.0});
    const std::vector<double> point = SaTest::ramp(8);

    const double loss = probe.value(point);

    double total = 0.0;
    for (const double value : point)
        total += std::exp(0.5 * value);
    EXPECT_NEAR(loss, std::log(total) - 0.5 * point[0], 1e-12);
}

/** @brief Tests that the gate keeps the sample shape and refuses another width. */
TEST(Small_BlockSqueezeExcite, TheShapeIsKept)
{
    const SqueezeExcite block(8, 2);

    EXPECT_EQ(block.output_shape(Shape{4, 4, 8}).value(), (Shape{4, 4, 8}));
    SA_EXPECT_FAILURE(block.output_shape(Shape{4, 4, 6}).status(),
                      StatusCode::InvalidDescription, "8");
}

/** @brief Tests the gradient of the map through the pooled gate. */
TEST_F(Medium_BlockSqueezeExcite, TheInputGradientMatchesCentralDifferences)
{
    SqueezeExcite block(2, 1);
    SaTest::GradientProbe probe(
        backend(), Shape{1, 8},
        [&block](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            return trace_flat(block, builder, x);
        },
        SaTest::GradientProbeOptions::noise_filled(23));
    std::vector<double> point = SaTest::ramp(8);
    for (double& value : point)
        value *= 0.2;

    SaTest::expect_gradient_matches(probe, point);
}
