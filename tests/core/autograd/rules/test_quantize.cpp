/**************************************************************************/
/* test_quantize.cpp                                             */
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
 * @brief Tests the fake quantisation's gradients against the straight-through surrogate.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/autograd/rules/quantize.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/fake_quant_grid.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using Graph::FakeQuantGrid;
using Graph::QuantAxis;

namespace
{
    /** @brief The step of a central difference. */
    constexpr double K_H = 1e-6;

    /** @brief The straight-through surrogate: round() replaced by a fixed offset. */
    double surrogate(double x, double s, double offset, const FakeQuantGrid& grid)
    {
        const double q = x / s + offset + grid.zero_point;
        return (std::min(std::max(q, double(grid.q_min)), double(grid.q_max)) -
                grid.zero_point) * s;
    }

    class Medium_FakeQuantizeGradient : public SaTest::EngineTest
    {
        protected:
            /**
             * @brief Compares the gradients of sum(c * fake_quantize(x, s)) over [2, 3] values
             *        with central differences of the surrogate, x and s held at their point.
             */
            void expect_surrogate_gradients(const std::vector<double>& x,
                                            const std::vector<double>& s,
                                            const FakeQuantGrid& grid)
            {
                const std::vector<double> c{1.0, -2.0, 3.0, 0.5, -1.0, 2.0};
                Graph::Graph graph;
                const Graph::GraphBuilder builder(graph);
                const Graph::ValueID input = builder.parameter(Shape{2, 3}, "x", DType::Float64);
                const Graph::ValueID scale = builder.parameter(
                    Shape{static_cast<std::int64_t>(s.size())}, "s", DType::Float64);
                const Graph::ValueID weights =
                    builder.parameter(Shape{2, 3}, "c", DType::Float64);
                const Graph::Traced loss = builder.sum_along(
                    builder.reshape(
                        builder.mul(builder.fake_quantize(input, scale, grid), weights),
                        Shape{6, 1}),
                    Shape{1}, Graph::BroadcastSide::Trailing);
                const std::vector<Graph::ValueID> wrt{input, scale};
                SA_ASSERT_OK_AND_ASSIGN(
                    const std::vector<Graph::ValueID> gradients,
                    Autograd::differentiate(graph, Graph::Traced(loss).value(),
                                            SushiRuntime::span<const Graph::ValueID>(
                                                wrt.data(), wrt.size())));

                Graph::TensorPool pool(backend().engine());
                SA_EXPECT_OK(pool.materialise_leaves(graph));
                SaTest::write_tensor(pool.tensor(input), x);
                SaTest::write_tensor(pool.tensor(scale), s);
                SaTest::write_tensor(pool.tensor(weights), c);
                const std::unique_ptr<Graph::CompiledStep> step = SaTest::require_value(
                    Graph::CompiledStep::compile(backend(), graph, pool));
                SA_EXPECT_OK(step->run());
                const std::vector<double> dx = SaTest::read_tensor(pool.tensor(gradients[0]));
                const std::vector<double> ds = SaTest::read_tensor(pool.tensor(gradients[1]));

                std::vector<double> expected(s.size(), 0.0);
                for (std::size_t i = 0; i < x.size(); ++i)
                {
                    const std::size_t at = grid.axis == QuantAxis::Leading ? i / 3
                                           : grid.axis == QuantAxis::Trailing ? i % 3
                                                                              : 0;
                    const double offset = std::nearbyint(x[i] / s[at]) - x[i] / s[at];
                    const double slope = (surrogate(x[i] + K_H, s[at], offset, grid) -
                                          surrogate(x[i] - K_H, s[at], offset, grid)) /
                                         (2.0 * K_H);
                    EXPECT_NEAR(dx[i], c[i] * slope, 1e-6) << i;
                    expected[at] += c[i] * (surrogate(x[i], s[at] + K_H, offset, grid) -
                                            surrogate(x[i], s[at] - K_H, offset, grid)) /
                                    (2.0 * K_H);
                }
                for (std::size_t k = 0; k < s.size(); ++k)
                    EXPECT_NEAR(ds[k], grid.gradient_scale * expected[k], 1e-6) << k;
            }

            /** @brief Returns a grid of -4 to 3 whose scale gradient is scaled by 0.25. */
            static FakeQuantGrid grid_of(QuantAxis axis)
            {
                FakeQuantGrid grid;
                grid.q_min = -4;
                grid.q_max = 3;
                grid.axis = axis;
                grid.gradient_scale = 0.25;
                return grid;
            }
    };
} // namespace

/** @brief Tests the gradients inside, below and above the clamp range with one scale. */
TEST_F(Medium_FakeQuantizeGradient, PerTensorInsideAndOutsideTheRange)
{
    expect_surrogate_gradients({-3.1, -1.4, -0.6, 0.1, 0.65, 2.65}, {0.5},
                               grid_of(QuantAxis::PerTensor));
}

/** @brief Tests that each channel's scale sums its own entries alone. */
TEST_F(Medium_FakeQuantizeGradient, PerChannelScalesSumTheirOwnEntries)
{
    expect_surrogate_gradients({-3.1, -1.4, -0.6, 0.2, 1.3, 4.6}, {0.5, 1.0},
                               grid_of(QuantAxis::Leading));
    expect_surrogate_gradients({-3.1, -1.4, -0.6, 0.2, 1.3, 4.6}, {0.5, 1.0, 2.0},
                               grid_of(QuantAxis::Trailing));
}
