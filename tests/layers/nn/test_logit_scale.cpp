/**************************************************************************/
/* test_logit_scale.cpp                                                   */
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
 * @file test_logit_scale.cpp
 * @brief Tests the columns a logit scale node publishes and its row.
 * @author Mustafa Garip
 */

#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/nn/logit_scale.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    class Medium_LogitScale : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that each row holds exp(log_scale) and the bias, whatever the input. */
TEST_F(Medium_LogitScale, EveryRowHoldsTheScaleAndTheBias)
{
    NN::LogitScale node(10.0, -2.0);
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID x = builder.input(Shape{3, 4}, "x", DType::Float64);
    std::vector<Graph::ValueID> outputs;

    SA_EXPECT_OK(node.forward(NN::Trace::evaluation(builder), NN::ValueSpan(&x, 1), outputs));

    ASSERT_EQ(outputs.size(), 2u);
    Graph::TensorPool pool(backend().engine());
    SA_EXPECT_OK(pool.materialise_leaves(graph));
    std::vector<std::pair<std::string, NN::Parameter*>> held;
    auto keep = [&held](const std::string& name, NN::Parameter& parameter)
    {
        held.emplace_back(name, &parameter);
    };
    auto ignore = [](const std::string&, auto&)
    {

    };
    const NN::StateVisitor visitor(keep, ignore);
    node.walk_state("head", visitor);
    ASSERT_EQ(held.size(), 2u);
    EXPECT_EQ(held[0].first, "head.log_scale");
    SaTest::write_tensor(pool.tensor(held[0].second->id_in(graph)),
                         std::vector<double>{std::log(10.0)});
    SaTest::write_tensor(pool.tensor(held[1].second->id_in(graph)), std::vector<double>{-2.0});

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Graph::CompiledStep> step,
                            Graph::CompiledStep::compile(backend(), graph, pool));
    SA_EXPECT_OK(step->run());
    const std::vector<double> scales = SaTest::read_tensor(pool.tensor(outputs[0]));
    const std::vector<double> biases = SaTest::read_tensor(pool.tensor(outputs[1]));

    ASSERT_EQ(scales.size(), 3u);
    for (std::size_t row = 0; row < 3; ++row)
    {
        EXPECT_NEAR(scales[row], 10.0, 1e-12);
        EXPECT_EQ(biases[row], -2.0);
    }
}

/** @brief Tests that the row refuses a scale of zero and an unknown key. */
TEST(Small_LogitScale, RefusesAScaleOfZeroAndAnUnknownKey)
{
    const std::vector<Shape> read{Shape{4}};
    const NN::ShapeSpan shapes(read.data(), read.size());

    SA_EXPECT_FAILURE(
        NN::make_logit_scale_node(shapes, SaTest::require_value(Config::parse_json(
                                              R"({"init_scale": 0})", "<test>")),
                                  "layer 1 'logit_scale'")
            .status(),
        StatusCode::InvalidDescription, "init_scale");
    SA_EXPECT_FAILURE(
        NN::make_logit_scale_node(shapes, SaTest::require_value(Config::parse_json(
                                              R"({"scale": 2})", "<test>")),
                                  "layer 1 'logit_scale'")
            .status(),
        StatusCode::InvalidDescription, "'scale'");
}
