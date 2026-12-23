/**************************************************************************/
/* test_quantize.cpp                                                      */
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
 * @file test_quantize.cpp
 * @brief Tests the compiled fake quantisation against rounding done on the host.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/fake_quant_grid.hpp>
#include <SushiAI/graph/lowering/quantize.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using Graph::FakeQuantGrid;
using Graph::QuantAxis;

namespace
{
    /** @brief Twelve values of a [3, 4] tensor, ties and clamped values among them. */
    const std::vector<double> K_VALUES{-100.0, -2.5, -1.5, -0.5, 0.5, 1.5,
                                       2.5,    3.3,  100.0, 0.1, -0.9, 7.0};

    class Medium_FakeQuantizeLowering : public SaTest::EngineTest
    {
        protected:
            /** @brief Returns the value, mask and step of K_VALUES under @p scales. */
            std::vector<std::vector<double>> run(const std::vector<double>& scales,
                                                 const FakeQuantGrid& grid)
            {
                Graph::Graph graph;
                const Graph::GraphBuilder builder(graph);
                const Graph::ValueID x = builder.parameter(Shape{3, 4}, "x", DType::Float32);
                const Graph::ValueID s = builder.parameter(
                    Shape{static_cast<std::int64_t>(scales.size())}, "s", DType::Float32);
                const std::vector<Graph::ValueID> outputs{
                    Graph::Traced(builder.fake_quantize(x, s, grid)).value(),
                    Graph::Traced(builder.fake_quantize_mask(x, s, grid)).value(),
                    Graph::Traced(builder.fake_quantize_step(x, s, grid)).value()};

                Graph::TensorPool pool(backend().engine());
                SA_EXPECT_OK(pool.materialise_leaves(graph));
                SaTest::write_tensor(pool.tensor(x), K_VALUES);
                SaTest::write_tensor(pool.tensor(s), scales);
                const std::unique_ptr<Graph::CompiledStep> step = SaTest::require_value(
                    Graph::CompiledStep::compile(backend(), graph, pool));
                SA_EXPECT_OK(step->run());

                std::vector<std::vector<double>> read;
                for (const Graph::ValueID output : outputs)
                    read.push_back(SaTest::read_tensor(pool.tensor(output)));
                return read;
            }

            /** @brief Expects run() to equal rounding ties to even by the scale of each value. */
            void expect_reference(const std::vector<double>& scales, const FakeQuantGrid& grid)
            {
                const std::vector<std::vector<double>> read = run(scales, grid);
                for (std::size_t i = 0; i < K_VALUES.size(); ++i)
                {
                    const std::size_t at = grid.axis == QuantAxis::Leading ? i / 4
                                           : grid.axis == QuantAxis::Trailing ? i % 4
                                                                              : 0;
                    const double s = scales[at];
                    const double ratio = static_cast<float>(K_VALUES[i]) / static_cast<float>(s);
                    const double q = std::nearbyint(ratio) + grid.zero_point;
                    const double clamped = std::min(std::max(q, double(grid.q_min)),
                                                    double(grid.q_max));
                    EXPECT_FLOAT_EQ(read[0][i], (clamped - grid.zero_point) * s) << i;
                    EXPECT_EQ(read[1][i], q == clamped ? 1.0 : 0.0) << i;
                    const double step = q == clamped ? std::nearbyint(ratio) - ratio
                                                     : clamped - grid.zero_point;
                    EXPECT_NEAR(read[2][i], step, 1e-5) << i;
                }
            }
    };
} // namespace

/** @brief Tests one scale for the whole tensor, rounding ties to even. */
TEST_F(Medium_FakeQuantizeLowering, ASymmetricGridEqualsTheHostReference)
{
    FakeQuantGrid grid;
    grid.q_min = -4;
    grid.q_max = 3;

    expect_reference({1.0}, grid);
}

/** @brief Tests one scale per row and per column, with a zero point. */
TEST_F(Medium_FakeQuantizeLowering, AScalePerChannelEqualsTheHostReference)
{
    FakeQuantGrid grid;
    grid.q_min = 0;
    grid.q_max = 15;
    grid.zero_point = 8;
    grid.axis = QuantAxis::Leading;
    expect_reference({1.0, 0.5, 0.25}, grid);

    grid.axis = QuantAxis::Trailing;
    expect_reference({1.0, 0.5, 0.25, 2.0}, grid);
}

/** @brief Tests that a scale of another size and an empty grid are refused. */
TEST_F(Medium_FakeQuantizeLowering, TheBuilderRefusesAScaleOrGridItCannotUse)
{
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID x = builder.parameter(Shape{3, 4}, "x", DType::Float32);
    const Graph::ValueID s = builder.parameter(Shape{3}, "s", DType::Float32);
    FakeQuantGrid grid;

    SA_EXPECT_FAILURE(Graph::Traced(builder.fake_quantize(x, s, grid)).status(),
                      StatusCode::InvalidDescription, "[1]");
}
