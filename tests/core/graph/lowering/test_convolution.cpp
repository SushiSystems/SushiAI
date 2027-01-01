/**************************************************************************/
/* test_convolution.cpp                                                   */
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
 * @file test_convolution.cpp
 * @brief Tests the table of the fused convolutions and what its rows compute on the device.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/lowering/convolution.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/host_evaluator.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/lowering/all.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <support/test_names.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using Graph::CompiledStep;
using Graph::GraphBuilder;
using Graph::LoweringRule;
using Graph::TensorPool;
using Graph::ValueID;

namespace
{
    /** @brief The filters of the convolution under test. */
    constexpr std::int64_t K_FILTERS = 5;

    /** @brief The channels of its image. */
    constexpr std::int64_t K_CHANNELS = 4;

    /** @brief The attribute slot of the leaky slope. */
    constexpr std::size_t K_SLOPE_SLOT = 8;

    /** @brief Pairs an operation with the row the header names for it. */
    struct ExpectedRow
    {
        std::size_t index; /**< The position of the row in the table. */
        OpID op;           /**< The operation. */
        LoweringRule rule; /**< The row that lowers it. */
    };

    /** @brief Lists the rows of the table in the order the header writes them. */
    const std::array<ExpectedRow, 6> K_EXPECTED_ROWS = {{
        {0, Ops::K_CONVOLUTION.id, &Graph::lower_convolution},
        {1, Ops::K_CONVOLUTION_SILU.id, &Graph::lower_convolution_silu},
        {2, Ops::K_CONVOLUTION_MISH.id, &Graph::lower_convolution_mish},
        {3, Ops::K_CONVOLUTION_LEAKY_RELU.id, &Graph::lower_convolution_leaky_relu},
        {4, Ops::K_CONVOLUTION_BACKWARD_INPUT.id, &Graph::lower_convolution_backward_input},
        {5, Ops::K_CONVOLUTION_BACKWARD_WEIGHT.id, &Graph::lower_convolution_backward_weight},
    }};

    /** @brief Runs once per row the header names for the table. */
    class Small_ConvolutionRow : public ::testing::TestWithParam<ExpectedRow>
    {

    };

    /** @brief Describes one convolution over a [2, 9, 8, K_CHANNELS] image. */
    struct ConvolutionCase
    {
        const char* name;    /**< The suffix of the test. */
        OpID op;             /**< The forward operation. */
        std::int64_t kernel; /**< Taps along each spatial axis. */
        std::int64_t stride; /**< The stride along each spatial axis. */
        std::int64_t pad;    /**< The padding on each side. */
        bool has_bias;       /**< Whether the forward reads a bias. */
        double slope;        /**< The leaky slope, exact in binary. */
        double tolerance;    /**< The error allowed, relative to the largest expected value. */
    };

    /** @brief Provides the Engine every case records on. */
    class Medium_ConvolutionLowering : public SaTest::EngineTest,
                                       public ::testing::WithParamInterface<ConvolutionCase>
    {

    };

    /** @brief Holds a graph of the three convolution nodes and its leaves. */
    struct Convolution
    {
        Graph::Graph graph;                  /**< The forward and both gradients. */
        std::vector<ValueID> leaves;         /**< What the test writes. */
        std::array<ValueID, 3> results = {}; /**< The output and the two gradients. */
    };

    /** @brief Emits the forward of @p row and its gradients with their attributes. */
    void build(Convolution& built, const ConvolutionCase& row)
    {
        const GraphBuilder builder(built.graph);
        const Shape image{2, 9, 8, K_CHANNELS};
        const std::int64_t out_h = (image[1] + 2 * row.pad - row.kernel) / row.stride + 1;
        const std::int64_t out_w = (image[2] + 2 * row.pad - row.kernel) / row.stride + 1;
        const std::int64_t taps = row.kernel * row.kernel * K_CHANNELS;
        const Shape rows{2 * out_h * out_w, K_FILTERS};

        const ValueID x = builder.input(image, "x");
        const ValueID bank = builder.parameter(Shape{K_FILTERS, taps}, "bank");
        const ValueID dy = builder.input(rows, "dy");
        built.leaves = {x, bank, dy};
        std::vector<ValueID> operands{x, bank};
        if (row.has_bias)
        {
            operands.push_back(builder.parameter(Shape{K_FILTERS}, "bias"));
            built.leaves.push_back(operands.back());
        }

        const auto kernel = static_cast<double>(row.kernel);
        const auto stride = static_cast<double>(row.stride);
        const auto pad = static_cast<double>(row.pad);
        const Graph::Attributes window{{kernel, kernel, stride, stride, 1.0, 1.0, pad, pad,
                                        static_cast<double>(out_h), static_cast<double>(out_w)}};
        Graph::Attributes forward{{kernel, kernel, stride, stride, 1.0, 1.0, pad, pad}};
        forward.values[K_SLOPE_SLOT] = row.slope;

        const ValueID y = built.graph.add_value(Shape{2, out_h, out_w, K_FILTERS}, DType::Float32,
                                                Graph::Lifetime::Activation, "y");
        const ValueID dx = built.graph.add_value(image, DType::Float32,
                                                 Graph::Lifetime::Activation, "dx");
        const ValueID dbank = built.graph.add_value(Shape{K_FILTERS, taps}, DType::Float32,
                                                    Graph::Lifetime::Activation, "dbank");
        built.graph.add_node(row.op, operands, {y}, forward);
        built.graph.add_node(Ops::K_CONVOLUTION_BACKWARD_INPUT.id, {dy, bank}, {dx}, window);
        built.graph.add_node(Ops::K_CONVOLUTION_BACKWARD_WEIGHT.id, {dy, x}, {dbank}, window);
        built.results = {y, dx, dbank};
    }

    /** @brief Returns small integers of both signs for the elements of @p value. */
    std::vector<double> integers(const Graph::Graph& graph, ValueID value)
    {
        std::vector<double> elements(
            static_cast<std::size_t>(graph.value(value).shape.num_elements()));
        for (std::size_t at = 0; at < elements.size(); ++at)
            elements[at] = static_cast<double>((at * 7 + value) % 7) - 3.0;
        return elements;
    }

    /** @brief Expects @p got to be @p want within @p tolerance of its largest value. */
    void expect_close(const std::vector<double>& got, const std::vector<double>& want,
                      double tolerance)
    {
        ASSERT_EQ(got.size(), want.size());
        double largest = 0.0;
        for (const double value : want)
            largest = std::max(largest, std::fabs(value));
        ASSERT_GT(largest, 0.0) << "the case would accept a result of zeros";

        for (std::size_t at = 0; at < want.size(); ++at)
            ASSERT_NEAR(got[at], want[at], tolerance * largest) << "at " << at;
    }

    /** @brief Bounds the SiLU row: an exponential, an add and a division in FLOAT32. */
    constexpr double K_SILU_TOLERANCE = 16.0 * TestSupport::unit_roundoff<float>();

    /** @brief Bounds the Mish row: an exponential, two polynomials and a division in FLOAT32. */
    constexpr double K_MISH_TOLERANCE = 32.0 * TestSupport::unit_roundoff<float>();
} // namespace

/** @brief Tests that the table holds one row for each row the header names, and no other. */
TEST(Small_ConvolutionLowerings, TheTableHoldsExactlyTheRowsTheHeaderNames)
{
    EXPECT_EQ(Graph::K_CONVOLUTION_LOWERINGS.size(), K_EXPECTED_ROWS.size());
}

/** @brief Tests that a row pairs its operation with the function the header names. */
TEST_P(Small_ConvolutionRow, EachRowPairsItsOperationWithItsLowering)
{
    const ExpectedRow row = GetParam();
    ASSERT_LT(row.index, Graph::K_CONVOLUTION_LOWERINGS.size());
    const Graph::LoweringEntry& entry = Graph::K_CONVOLUTION_LOWERINGS[row.index];

    EXPECT_EQ(entry.op, row.op);
    EXPECT_EQ(entry.rule, row.rule);
    EXPECT_EQ(entry.scratch, nullptr);
    EXPECT_EQ(Graph::find_lowering(row.op), row.rule);
}

INSTANTIATE_TEST_SUITE_P(, Small_ConvolutionRow, ::testing::ValuesIn(K_EXPECTED_ROWS),
                         [](const ::testing::TestParamInfo<ExpectedRow>& info)
                         {
                             std::string name(Ops::name_of(info.param.op));
                             name.replace(0, name.find('.') + 1, "");
                             return ::SushiAI::Test::parameter_name(name);
                         });

/** @brief Tests that the device writes what the host rules give, forward and both gradients. */
TEST_P(Medium_ConvolutionLowering, TheDeviceGivesTheHostsValues)
{
    Convolution built;
    build(built, GetParam());
    Graph::HostEvaluator host(built.graph);
    TensorPool pool(*engine);
    SA_EXPECT_OK(pool.materialise_leaves(built.graph));
    for (const ValueID leaf : built.leaves)
    {
        SA_EXPECT_OK(host.write(leaf, integers(built.graph, leaf)));
        SaTest::write_tensor(pool.tensor(leaf), integers(built.graph, leaf));
    }
    SA_EXPECT_OK(host.run());

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompiledStep> step,
                            CompiledStep::compile(backend(), built.graph, pool, nullptr));
    SA_EXPECT_OK(step->run());

    const std::array<double, 3> tolerances = {GetParam().tolerance, 0.0, 0.0};
    for (std::size_t at = 0; at < built.results.size(); ++at)
    {
        SCOPED_TRACE(built.graph.value(built.results[at]).debug_name);
        SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> want, host.read(built.results[at]));
        expect_close(SaTest::read_tensor(pool.tensor(built.results[at])), want, tolerances[at]);
    }
}

INSTANTIATE_TEST_SUITE_P(
    , Medium_ConvolutionLowering,
    ::testing::Values(
        ConvolutionCase{"Plain", Ops::K_CONVOLUTION.id, 3, 1, 1, false, 0.0, 0.0},
        ConvolutionCase{"Bias", Ops::K_CONVOLUTION.id, 3, 2, 1, true, 0.0, 0.0},
        ConvolutionCase{"SiLU", Ops::K_CONVOLUTION_SILU.id, 3, 1, 1, true, 0.0, K_SILU_TOLERANCE},
        ConvolutionCase{"Mish", Ops::K_CONVOLUTION_MISH.id, 3, 1, 1, true, 0.0, K_MISH_TOLERANCE},
        ConvolutionCase{"LeakyReLU", Ops::K_CONVOLUTION_LEAKY_RELU.id, 3, 2, 1, true, 0.125, 0.0},
        ConvolutionCase{"OneTap", Ops::K_CONVOLUTION.id, 1, 1, 0, true, 0.0, 0.0}),
    [](const ::testing::TestParamInfo<ConvolutionCase>& info) { return info.param.name; });
