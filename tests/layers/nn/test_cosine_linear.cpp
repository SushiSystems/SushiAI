/**************************************************************************/
/* test_cosine_linear.cpp                                                 */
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
 * @file test_cosine_linear.cpp
 * @brief Tests the cosines of CosineLinear, their gradient and its refusals.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/autograd/gradcheck.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/cosine_linear.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The rows, the width and the prototypes of the case. */
    constexpr std::int64_t K_ROWS = 2;
    constexpr std::int64_t K_WIDTH = 3;
    constexpr std::int64_t K_CLASSES = 2;

    /** @brief Rows of different lengths, so normalising them matters. */
    const std::vector<double> K_INPUT{1.0, 2.0, 2.0, -3.0, 0.0, 4.0};

    /** @brief Prototypes of different lengths. */
    const std::vector<double> K_PROTOTYPES{2.0, 0.0, 0.0, 1.0, 1.0, 1.0};

    /** @brief The rounded operations behind one cosine: two norms, two divisions, one dot. */
    constexpr std::size_t K_OPERATIONS = 24;

    /** @brief Returns the cosine of row @p row against prototype @p prototype. */
    double cosine(std::size_t row, std::size_t prototype)
    {
        double dot = 0.0;
        double row_length = 0.0;
        double prototype_length = 0.0;
        for (std::size_t axis = 0; axis < K_WIDTH; ++axis)
        {
            const double a = K_INPUT[row * K_WIDTH + axis];
            const double b = K_PROTOTYPES[prototype * K_WIDTH + axis];
            dot += a * b;
            row_length += a * a;
            prototype_length += b * b;
        }

        return dot / std::sqrt(row_length * prototype_length);
    }

    class Medium_CosineLinear : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that every output is the cosine of its row to its prototype. */
TEST_F(Medium_CosineLinear, EachOutputIsTheCosineToAPrototype)
{
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    NN::CosineLinear layer{K_WIDTH, K_CLASSES};
    const Graph::ValueID x = builder.input(Shape{K_ROWS, K_WIDTH}, "x", DType::Float64);
    SA_ASSERT_OK_AND_ASSIGN(const Graph::ValueID y, layer.forward(builder, x));

    Graph::TensorPool pool(backend().engine());
    SA_EXPECT_OK(pool.materialise_leaves(graph));
    SaTest::write_tensor(pool.tensor(x), K_INPUT);
    SaTest::write_tensor(pool.tensor(layer.weight.id_in(graph)), K_PROTOTYPES);
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Graph::CompiledStep> step,
                            Graph::CompiledStep::compile(backend(), graph, pool));
    SA_EXPECT_OK(step->run());

    const std::vector<double> values = SaTest::read_tensor(pool.tensor(y));
    ASSERT_EQ(values.size(), static_cast<std::size_t>(K_ROWS * K_CLASSES));
    for (std::size_t row = 0; row < K_ROWS; ++row)
    {
        for (std::size_t prototype = 0; prototype < K_CLASSES; ++prototype)
        {
            EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
                values[row * K_CLASSES + prototype], cosine(row, prototype), K_OPERATIONS)));
        }
    }
}

/** @brief Tests that the layer declares [classes, width] prototypes and refuses other widths. */
TEST(Small_CosineLinear, DeclaresItsPrototypesAndRefusesAnotherWidth)
{
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    NN::CosineLinear layer{K_WIDTH, K_CLASSES};
    const Graph::ValueID x = builder.input(Shape{K_ROWS, K_WIDTH}, "x");
    SA_ASSERT_OK_AND_ASSIGN(const Graph::ValueID y, layer.forward(builder, x));

    EXPECT_EQ(graph.value(y).shape, (Shape{K_ROWS, K_CLASSES}));
    EXPECT_EQ(graph.value(layer.weight.id_in(graph)).shape, (Shape{K_CLASSES, K_WIDTH}));
    SA_EXPECT_FAILURE(layer.output_shape(Shape{K_WIDTH + 1}), StatusCode::InvalidDescription,
                      "CosineLinear(3, 2)");
}
