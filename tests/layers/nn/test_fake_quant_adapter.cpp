/**************************************************************************/
/* test_fake_quant_adapter.cpp                                            */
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
 * @file test_fake_quant_adapter.cpp
 * @brief Tests a fake quantised layer against the float layer over values rounded on the host.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/fake_quant_adapter.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/lora_adapter.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/quantized_port.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include "layer_run.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using SaTest::ramp;

namespace
{
    const std::vector<double> K_WEIGHT{0.91, -0.37, 0.22, -1.3, 0.05, 0.64};
    const std::vector<double> K_BIAS{0.25, -0.5};
    const std::vector<double> K_INPUT{0.1, 0.8, 1.7, 0.45, 0.0, 1.2};
    const std::vector<double> K_SEED{1.0, -0.5, 0.75, 2.0};

    /** @brief Returns clamp(round(v / s), lo, hi) * s for every value of @p values. */
    std::vector<double> rounded(const std::vector<double>& values, double s, int lo, int hi)
    {
        std::vector<double> out;
        for (const double v : values)
            out.push_back(std::min(std::max(std::nearbyint(v / s), double(lo)), double(hi)) * s);
        return out;
    }

    /** @brief The weight of one output channel of K_WEIGHT, rounded at its own scale. */
    std::vector<double> rounded_weight(const std::vector<double>& scales, int lo, int hi)
    {
        std::vector<double> out;
        for (std::size_t o = 0; o < 2; ++o)
        {
            const std::vector<double> row(K_WEIGHT.begin() + 3 * o,
                                          K_WEIGHT.begin() + 3 * o + 3);
            const std::vector<double> part = rounded(row, scales[o], lo, hi);
            out.insert(out.end(), part.begin(), part.end());
        }
        return out;
    }

    /** @brief Attaches a fake quantisation of @p bits to @p layer and returns it. */
    NN::FakeQuantAdapter* quantise(NN::Linear& layer, const NN::FakeQuantOptions& options)
    {
        auto owned = std::make_unique<NN::FakeQuantAdapter>(options);
        NN::FakeQuantAdapter* const adapter = owned.get();
        layer.adapter.attach(std::move(owned));
        return adapter;
    }

    /** @brief The gradients of sum(K_SEED * layer(x)) by parameter name. */
    SaTest::NamedValues gradients(ExecutionBackend& backend, NN::Linear& layer,
                                  const std::vector<double>& input,
                                  const SaTest::NamedValues& values)
    {
        Graph::Graph graph;
        const Graph::GraphBuilder builder(graph);
        const Graph::ValueID x = builder.input(Shape{2, 3}, "x", DType::Float64);
        const Graph::ValueID y = layer.forward(NN::Trace::evaluation(builder), x);
        const Graph::ValueID c = builder.input(Shape{2, 2}, "c", DType::Float64);
        const Graph::Traced loss = builder.sum_along(
            builder.reshape(builder.mul(y, c), Shape{4, 1}), Shape{1},
            Graph::BroadcastSide::Trailing);

        std::vector<std::string> names;
        std::vector<Graph::ValueID> wrt;
        std::vector<std::pair<Graph::ValueID, std::vector<double>>> leaves;
        NN::for_each_parameter(layer, [&](const std::string& name, NN::Parameter& held)
        {
            leaves.emplace_back(held.id_in(graph), values.at(name));
            if (held.is_trainable())
            {
                names.push_back(name);
                wrt.push_back(held.id_in(graph));
            }
        });
        const std::vector<Graph::ValueID> grads = SaTest::require_value(Autograd::differentiate(
            graph, Graph::Traced(loss).value(),
            SushiRuntime::span<const Graph::ValueID>(wrt.data(), wrt.size())));

        Graph::TensorPool pool(backend.engine());
        SA_EXPECT_OK(pool.materialise_leaves(graph));
        SaTest::write_tensor(pool.tensor(x), input);
        SaTest::write_tensor(pool.tensor(c), K_SEED);
        for (const auto& [id, leaf] : leaves)
            SaTest::write_tensor(pool.tensor(id), leaf);
        const std::unique_ptr<Graph::CompiledStep> step =
            SaTest::require_value(Graph::CompiledStep::compile(backend, graph, pool));
        SA_EXPECT_OK(step->run());

        SaTest::NamedValues out;
        for (std::size_t i = 0; i < names.size(); ++i)
            out[names[i]] = SaTest::read_tensor(pool.tensor(grads[i]));
        return out;
    }

    class Medium_FakeQuantAdapter : public SaTest::EngineTest
    {

    };

    class Medium_FakeQuantWidths : public SaTest::EngineTest,
                                   public ::testing::WithParamInterface<int>
    {

    };
} // namespace

/** @brief Tests that the output is Q(W) Q(x) + b with one weight scale per output. */
TEST_P(Medium_FakeQuantWidths, TheOutputIsTheFloatLayerOverRoundedValues)
{
    const int q = (1 << (GetParam() - 1)) - 1;
    NN::FakeQuantOptions options;
    options.weight_bits = GetParam();
    options.activation_bits = GetParam();
    NN::Linear layer{3, 2};
    quantise(layer, options);
    const std::vector<double> scales{0.91 / q, 1.3 / q};
    const double step = 1.7 / q;

    const std::vector<double> out = SaTest::run_module(
        backend(), layer, Shape{2, 3}, K_INPUT,
        {{"weight", K_WEIGHT}, {"bias", K_BIAS}, {"weight_scale", scales},
         {"activation_scale", {step}}});

    const std::vector<double> w = rounded_weight(scales, -q - 1, q);
    const std::vector<double> x = rounded(K_INPUT, step, -q - 1, q);
    for (std::size_t i = 0; i < 4; ++i)
    {
        double expected = K_BIAS[i % 2];
        for (std::size_t k = 0; k < 3; ++k)
            expected += w[(i % 2) * 3 + k] * x[(i / 2) * 3 + k];
        EXPECT_NEAR(out[i], expected, 1e-12) << i;
    }
}

/** @brief Tests that the gradient is the float layer's gradient at the rounded values. */
TEST_P(Medium_FakeQuantWidths, TheGradientIsTheStraightThroughOne)
{
    const int q = (1 << (GetParam() - 1)) - 1;
    NN::FakeQuantOptions options;
    options.weight_bits = GetParam();
    options.activation_bits = GetParam();
    NN::Linear quantised{3, 2};
    quantise(quantised, options);
    NN::Linear plain{3, 2};
    const std::vector<double> scales{0.91 / q, 1.3 / q};
    const double step = 1.7 / q;

    const SaTest::NamedValues through = gradients(
        backend(), quantised, K_INPUT,
        {{"weight", K_WEIGHT}, {"bias", K_BIAS}, {"weight_scale", scales},
         {"activation_scale", {step}}});
    const SaTest::NamedValues reference = gradients(
        backend(), plain, rounded(K_INPUT, step, -q - 1, q),
        {{"weight", rounded_weight(scales, -q - 1, q)}, {"bias", K_BIAS}});

    for (std::size_t i = 0; i < K_WEIGHT.size(); ++i)
        EXPECT_NEAR(through.at("weight")[i], reference.at("weight")[i], 1e-12) << i;
    EXPECT_EQ(through.at("bias"), reference.at("bias"));
}

INSTANTIATE_TEST_SUITE_P(Bits, Medium_FakeQuantWidths, ::testing::Values(4, 8));

/** @brief Tests that a learned weight scale takes the step size gradient of Esser et al. */
TEST_F(Medium_FakeQuantAdapter, ALearnedScaleTakesTheStepGradient)
{
    NN::FakeQuantOptions options;
    options.weight_bits = 4;
    options.activation_bits = 0;
    options.learn_scale = true;
    NN::Linear layer{3, 2};
    quantise(layer, options);
    const std::vector<double> scales{0.2, 0.3};

    const SaTest::NamedValues through = gradients(
        backend(), layer, K_INPUT,
        {{"weight", K_WEIGHT}, {"bias", K_BIAS}, {"weight_scale", scales}});

    for (std::size_t o = 0; o < 2; ++o)
    {
        double expected = 0.0;
        for (std::size_t k = 0; k < 3; ++k)
        {
            const double ratio = K_WEIGHT[o * 3 + k] / scales[o];
            const double g = K_SEED[o] * K_INPUT[k] + K_SEED[2 + o] * K_INPUT[3 + k];
            expected += g * (std::nearbyint(ratio) - ratio);
        }
        EXPECT_NEAR(through.at("weight_scale")[o], expected / std::sqrt(3.0 * 7.0), 1e-12)
            << o;
    }
}

/** @brief Tests that an offset grid rounds a non-negative input onto [offset, ...]. */
TEST_F(Medium_FakeQuantAdapter, AnOffsetGridRoundsTheInput)
{
    NN::FakeQuantOptions options;
    options.weight_bits = 8;
    options.activation_bits = 4;
    options.symmetric_activations = false;
    NN::Linear layer{3, 2};
    layer.use_bias = false;
    quantise(layer, options);
    const std::vector<double> scales{0.91 / 127, 1.3 / 127};
    const double step = 0.11;
    const double offset = -2 * step;

    const std::vector<double> out = SaTest::run_module(
        backend(), layer, Shape{2, 3}, K_INPUT,
        {{"weight", K_WEIGHT}, {"weight_scale", scales}, {"activation_scale", {step}},
         {"activation_offset", {offset}}});

    const std::vector<double> w = rounded_weight(scales, -128, 127);
    std::vector<double> x;
    for (const double v : K_INPUT)
        x.push_back(rounded({v - offset}, step, 0, 15)[0] + offset);
    for (std::size_t i = 0; i < 4; ++i)
    {
        double expected = 0.0;
        for (std::size_t k = 0; k < 3; ++k)
            expected += w[(i % 2) * 3 + k] * x[(i / 2) * 3 + k];
        EXPECT_NEAR(out[i], expected, 1e-12) << i;
    }
}

/** @brief Tests that the fitted scales cover the values and that a merge rounds the weight. */
TEST_F(Medium_FakeQuantAdapter, FitsTheScalesAndMergesTheRoundedWeight)
{
    NN::Linear layer{3, 2};
    NN::FakeQuantAdapter* const adapter = quantise(layer, NN::FakeQuantOptions{});
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    layer.forward(NN::Trace::evaluation(builder), builder.input(Shape{2, 3}, "x",
                                                               DType::Float64));
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                            NN::ModelState::create(backend().engine(), layer));
    SaTest::write_tensor(*SaTest::require_value(state.tensor("weight")), K_WEIGHT);
    SaTest::write_tensor(*SaTest::require_value(state.tensor("weight_scale")),
                         std::vector<double>{0.0, 0.0});
    SaTest::write_tensor(*SaTest::require_value(state.tensor("activation_scale")),
                         std::vector<double>{0.0});
    EXPECT_FALSE(SaTest::require_value(adapter->fitted(state)));

    SA_EXPECT_OK(adapter->fit_scales(state, layer.weight.state(), -2.54, 1.0));
    SA_EXPECT_OK(adapter->merge_into(state, layer.weight.state()));

    EXPECT_TRUE(SaTest::require_value(adapter->fitted(state)));
    const std::vector<double> scales =
        SaTest::read_tensor(*SaTest::require_value(state.tensor("weight_scale")));
    EXPECT_DOUBLE_EQ(scales[0], 0.91 / 127);
    EXPECT_DOUBLE_EQ(scales[1], 1.3 / 127);
    EXPECT_DOUBLE_EQ(SaTest::read_tensor(*SaTest::require_value(
                         state.tensor("activation_scale")))[0],
                     2.54 / 127);
    EXPECT_EQ(SaTest::read_tensor(*SaTest::require_value(state.tensor("weight"))),
              rounded_weight(scales, -128, 127));
}

/** @brief Tests that a calibrating trace runs the float layer and reports what it reads. */
TEST_F(Medium_FakeQuantAdapter, ACalibratingTraceRunsTheFloatLayer)
{
    NN::Linear layer{3, 2};
    NN::FakeQuantAdapter* const adapter = quantise(layer, NN::FakeQuantOptions{});
    std::vector<NN::QuantizedPort> ports;
    Graph::ValueID input = Graph::K_NO_VALUE;

    const std::vector<double> out = SaTest::run_layer(
        backend(), Shape{2, 3}, K_INPUT,
        [&](const Graph::GraphBuilder& builder, Graph::ValueID x)
        {
            NN::Trace trace = NN::Trace::evaluation(builder);
            trace.collect(ports);
            input = x;
            return layer.forward(trace, x);
        },
        [&layer](const Graph::Graph& graph)
        {
            return SaTest::LeafValues{{layer.weight.id_in(graph), K_WEIGHT},
                                      {layer.bias.id_in(graph), K_BIAS}};
        });

    ASSERT_EQ(ports.size(), 1u);
    EXPECT_EQ(ports[0].input, input);
    EXPECT_EQ(ports[0].adapter, adapter);
    EXPECT_NEAR(out[0], 0.25 + 0.91 * 0.1 - 0.37 * 0.8 + 0.22 * 1.7, 1e-12);
}

/** @brief Tests that a grouped convolution takes a quantisation and refuses a LoRA pair. */
TEST_F(Medium_FakeQuantAdapter, AGroupedConvolutionTakesAQuantisationButNoLoRA)
{
    NN::Conv2d quantised = NN::Conv2d::same_padded(4, 4, 3, 1);
    quantised.groups = 2;
    quantised.adapter.attach(std::make_unique<NN::FakeQuantAdapter>(NN::FakeQuantOptions{}));
    NN::Conv2d low_rank = NN::Conv2d::same_padded(4, 4, 3, 1);
    low_rank.groups = 2;
    low_rank.adapter.attach(std::make_unique<NN::LoraAdapter>(NN::AdapterOptions{}));
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID x = builder.input(Shape{1, 3, 3, 4}, "x", DType::Float32);

    const NN::Trace accepted = NN::Trace::evaluation(builder);
    quantised.forward(accepted, x);
    const NN::Trace refused = NN::Trace::evaluation(builder);
    low_rank.forward(refused, x);

    SA_EXPECT_OK(accepted.status());
    SA_EXPECT_FAILURE(refused.status(), StatusCode::InvalidDescription, "low-rank");
}
