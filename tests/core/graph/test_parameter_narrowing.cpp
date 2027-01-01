/**************************************************************************/
/* test_parameter_narrowing.cpp                                           */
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
 * @file test_parameter_narrowing.cpp
 * @brief Tests that narrow_parameters moves the cast of a weight to whoever binds the weight.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/parameter_narrowing.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>

using namespace SushiAI;
using Graph::GraphBuilder;
using Graph::ValueID;

namespace
{
    /** @brief Holds a product of an input and a weight, both cast to HALF. */
    struct CastProduct
    {
        Graph::Graph graph;                   /**< The traced nodes. */
        ValueID weight = Graph::K_NO_VALUE;   /**< The FLOAT32 state leaf. */
        ValueID narrow = Graph::K_NO_VALUE;   /**< The weight in HALF. */
        ValueID product = Graph::K_NO_VALUE;  /**< The HALF product. */
    };

    /** @brief Traces the product of a [2, 3] input and a [3, 4] weight. */
    void build(CastProduct& traced)
    {
        const GraphBuilder builder(traced.graph);
        const ValueID x = builder.input(Shape{2, 3}, "x", DType::Half);
        traced.weight = builder.parameter(Shape{3, 4}, "weight");
        traced.graph.bind_state_leaf(Graph::StateID{1}, traced.weight);
        SA_ASSERT_OK_AND_ASSIGN(traced.narrow, builder.cast(traced.weight, DType::Half));
        SA_ASSERT_OK_AND_ASSIGN(traced.product, builder.matmul(x, traced.narrow));
    }

    /** @brief Runs the pass on @p graph with @p observed read from outside. */
    std::size_t narrow(Graph::Graph& graph, const std::vector<ValueID>& observed)
    {
        return Graph::narrow_parameters(
            graph, SushiRuntime::span<const ValueID>(observed.data(), observed.size()));
    }

    /** @brief Counts the casts of @p graph. */
    std::ptrdiff_t casts_of(const Graph::Graph& graph)
    {
        return std::count_if(graph.nodes().begin(), graph.nodes().end(),
                             [](const Graph::Node& node) { return node.op == Ops::K_CAST.id; });
    }
} // namespace

/** @brief Tests that a weight only its cast reads takes HALF and is read without the cast. */
TEST(Small_ParameterNarrowing, AWeightThatOnlyACastReadsTakesItsType)
{
    CastProduct traced;
    ASSERT_NO_FATAL_FAILURE(build(traced));

    EXPECT_EQ(narrow(traced.graph, {traced.product}), 1u);

    EXPECT_EQ(traced.graph.value(traced.weight).dtype, DType::Half);
    EXPECT_EQ(casts_of(traced.graph), 0);
    const Graph::Node& product = traced.graph.node(traced.graph.value(traced.product).producer);
    EXPECT_EQ(product.inputs[1], traced.weight);
}

/** @brief Tests that a weight another node reads in FLOAT32 keeps its type and its cast. */
TEST(Small_ParameterNarrowing, AWeightThatIsAlsoReadWideKeepsItsType)
{
    CastProduct traced;
    ASSERT_NO_FATAL_FAILURE(build(traced));
    const GraphBuilder builder(traced.graph);
    SA_ASSERT_OK_AND_ASSIGN(const ValueID wide, builder.exp(traced.weight));

    EXPECT_EQ(narrow(traced.graph, {traced.product, wide}), 0u);

    EXPECT_EQ(traced.graph.value(traced.weight).dtype, DType::Float32);
    EXPECT_EQ(casts_of(traced.graph), 1);
}

/** @brief Tests that a weight or a cast result read from outside keeps its type. */
TEST(Small_ParameterNarrowing, AnObservedWeightOrCastKeepsItsType)
{
    CastProduct traced;
    ASSERT_NO_FATAL_FAILURE(build(traced));

    EXPECT_EQ(narrow(traced.graph, {traced.weight, traced.product}), 0u);
    EXPECT_EQ(narrow(traced.graph, {traced.narrow, traced.product}), 0u);
}
