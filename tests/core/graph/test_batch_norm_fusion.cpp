/**************************************************************************/
/* test_batch_norm_fusion.cpp                                             */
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
 * @file test_batch_norm_fusion.cpp
 * @brief Tests the pass that computes an activation inside the batch normalisation before it.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/batch_norm_fusion.hpp>

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>

using namespace SushiAI;
using Graph::GraphBuilder;
using Graph::ValueID;

namespace
{
    /** @brief Holds the slope of the leaky rows. */
    constexpr double K_SLOPE = 0.25;

    /** @brief Holds the epsilon of every normalisation. */
    constexpr double K_EPSILON = 1e-3;

    /** @brief Describes one activation and what it becomes. */
    struct ActivationCase
    {
        const char* name;    /**< The suffix of the test. */
        OpID backward;       /**< Its gradient. */
        OpID fused;          /**< The normalisation with it. */
        OpID fused_backward; /**< The gradient of both. */
        double slope;        /**< The slope below zero, or 0 for a curve without one. */
    };

    /** @brief Lists the activations the pass takes. */
    const std::vector<ActivationCase> K_ACTIVATIONS = {
        {"SiLU", Ops::K_SILU_BACKWARD.id, Ops::K_BATCHNORM2D_SILU.id,
         Ops::K_BATCHNORM2D_SILU_BACKWARD.id, 0.0},
        {"Mish", Ops::K_MISH_BACKWARD.id, Ops::K_BATCHNORM2D_MISH.id,
         Ops::K_BATCHNORM2D_MISH_BACKWARD.id, 0.0},
        {"LeakyReLU", Ops::K_LEAKY_RELU_BACKWARD.id, Ops::K_BATCHNORM2D_LEAKY_RELU.id,
         Ops::K_BATCHNORM2D_LEAKY_RELU_BACKWARD.id, K_SLOPE},
    };

    /** @brief Holds a normalisation, its activation and the gradients of both. */
    struct NormGraph
    {
        Graph::Graph graph;                   /**< The traced nodes. */
        ValueID x = Graph::K_NO_VALUE;        /**< The image. */
        ValueID gamma = Graph::K_NO_VALUE;    /**< The scales. */
        ValueID beta = Graph::K_NO_VALUE;     /**< The shifts. */
        Graph::BatchNormResult norm{};        /**< What the normalisation writes. */
        ValueID y = Graph::K_NO_VALUE;        /**< The activated image. */
        ValueID dy = Graph::K_NO_VALUE;       /**< The gradient of the activated image. */
        Graph::BatchNormGrads gradients{};    /**< What the gradient writes. */
    };

    /** @brief Emits the activation of @p row over @p x. */
    Graph::Traced activate(const GraphBuilder& builder, ValueID x, const ActivationCase& row)
    {
        if (row.backward == Ops::K_LEAKY_RELU_BACKWARD.id)
            return builder.leaky_relu(x, row.slope);

        return row.backward == Ops::K_SILU_BACKWARD.id ? builder.silu(x) : builder.mish(x);
    }

    /** @brief Emits a normalisation of a [2, 3, 5, 4] image and the activation of @p row. */
    void build_forward(NormGraph& traced, const ActivationCase& row)
    {
        const GraphBuilder builder(traced.graph);
        traced.x = builder.input(Shape{2, 3, 5, 4}, "x");
        traced.gamma = builder.parameter(Shape{4}, "gamma");
        traced.beta = builder.parameter(Shape{4}, "beta");
        SA_ASSERT_OK_AND_ASSIGN(
            traced.norm, builder.batchnorm2d(traced.x, traced.gamma, traced.beta, K_EPSILON));
        SA_ASSERT_OK_AND_ASSIGN(traced.y, activate(builder, traced.norm.output, row));
    }

    /** @brief Emits the gradients of build_forward() as the backward pass writes them. */
    void build_gradients(NormGraph& traced, const ActivationCase& row)
    {
        const GraphBuilder builder(traced.graph);
        Graph::Attributes attributes;
        attributes.values[0] = row.slope;
        traced.dy = builder.input(Shape{2, 3, 5, 4}, "dy");
        const ValueID primal = row.slope == 0.0 ? traced.norm.output : traced.y;
        SA_ASSERT_OK_AND_ASSIGN(
            traced.gradients,
            builder.batchnorm2d_backward(
                builder.activation_backward(row.backward, traced.dy, primal, attributes),
                traced.x, traced.gamma, traced.norm.saved_mean, traced.norm.saved_inv_std));
    }

    /** @brief Runs the pass on @p traced with @p observed read from outside. */
    std::size_t fuse(NormGraph& traced, std::initializer_list<ValueID> observed)
    {
        const std::vector<ValueID> values(observed);
        return Graph::fuse_batch_norms(
            traced.graph, SushiRuntime::span<const ValueID>(values.data(), values.size()));
    }

    /** @brief Returns the nodes of @p graph that compute something, in order. */
    std::vector<Graph::Node> computing_nodes(const Graph::Graph& graph)
    {
        std::vector<Graph::Node> found;
        std::copy_if(graph.nodes().begin(), graph.nodes().end(), std::back_inserter(found),
                     [](const Graph::Node& node) { return node.op != Ops::K_LEAF.id; });
        return found;
    }

    /** @brief Returns the operations of computing_nodes(). */
    std::vector<OpID> operations(const Graph::Graph& graph)
    {
        std::vector<OpID> found;
        for (const Graph::Node& node : computing_nodes(graph))
            found.push_back(node.op);
        return found;
    }

    /** @brief Runs one case for each activation. */
    class Small_BatchNormFusion : public ::testing::TestWithParam<ActivationCase>
    {

    };
} // namespace

/** @brief Tests that a normalisation takes its activation, and its gradient the other's. */
TEST_P(Small_BatchNormFusion, ANormAndItsActivationAndTheirGradientsBecomeTwoNodes)
{
    NormGraph traced;
    ASSERT_NO_FATAL_FAILURE(build_forward(traced, GetParam()));
    ASSERT_NO_FATAL_FAILURE(build_gradients(traced, GetParam()));

    EXPECT_EQ(fuse(traced, {traced.y, traced.gradients.dx}), 1u);

    ASSERT_EQ(operations(traced.graph),
              (std::vector<OpID>{GetParam().fused, GetParam().fused_backward}));
    const std::vector<Graph::Node> nodes = computing_nodes(traced.graph);
    const Graph::Node& forward = nodes[0];
    EXPECT_EQ(forward.outputs, (decltype(forward.outputs){traced.y, traced.norm.saved_mean,
                                                          traced.norm.saved_inv_std,
                                                          traced.norm.batch_variance}));
    EXPECT_EQ(forward.attributes.get(0), K_EPSILON);
    EXPECT_EQ(forward.attributes.get(1), GetParam().slope);
    const Graph::Node& backward = nodes[1];
    EXPECT_EQ(backward.inputs, (decltype(backward.inputs){traced.dy, traced.x, traced.gamma,
                                                          traced.beta, traced.norm.saved_mean,
                                                          traced.norm.saved_inv_std}));
    EXPECT_EQ(backward.attributes.get(1), GetParam().slope);
}

/** @brief Tests that a graph with no gradient has its normalisation take the activation. */
TEST_P(Small_BatchNormFusion, ANormWithNoGradientTakesItsActivation)
{
    NormGraph traced;
    ASSERT_NO_FATAL_FAILURE(build_forward(traced, GetParam()));

    EXPECT_EQ(fuse(traced, {traced.y}), 1u);
    EXPECT_EQ(operations(traced.graph), std::vector<OpID>{GetParam().fused});
}

/** @brief Tests that a normalisation whose own image is observed is left as it is. */
TEST_P(Small_BatchNormFusion, ANormWhoseImageIsObservedStays)
{
    NormGraph traced;
    ASSERT_NO_FATAL_FAILURE(build_forward(traced, GetParam()));
    const std::vector<OpID> before = operations(traced.graph);

    EXPECT_EQ(fuse(traced, {traced.y, traced.norm.output}), 0u);
    EXPECT_EQ(operations(traced.graph), before);
}

/** @brief Tests that a normalisation whose own image a second node reads is left as it is. */
TEST_P(Small_BatchNormFusion, ANormWhoseImageAnotherNodeReadsStays)
{
    NormGraph traced;
    ASSERT_NO_FATAL_FAILURE(build_forward(traced, GetParam()));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID sum, GraphBuilder(traced.graph)
                                                   .add(traced.norm.output, traced.y));
    const std::vector<OpID> before = operations(traced.graph);

    EXPECT_EQ(fuse(traced, {sum}), 0u);
    EXPECT_EQ(operations(traced.graph), before);
}

INSTANTIATE_TEST_SUITE_P(, Small_BatchNormFusion, ::testing::ValuesIn(K_ACTIVATIONS),
                         [](const ::testing::TestParamInfo<ActivationCase>& info)
                         { return std::string(info.param.name); });
