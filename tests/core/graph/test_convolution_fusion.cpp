/**************************************************************************/
/* test_convolution_fusion.cpp                                            */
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
 * @file test_convolution_fusion.cpp
 * @brief Tests the pass that turns products over gathered windows into convolutions.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/convolution_fusion.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/host_evaluator.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>

using namespace SushiAI;
using Graph::ConvGeometry;
using Graph::GraphBuilder;
using Graph::Traced;
using Graph::ValueID;

namespace
{
    /** @brief The filters of every convolution of this file. */
    constexpr std::int64_t K_FILTERS = 3;

    /** @brief The slope of the leaky rows, exact in binary. */
    constexpr double K_SLOPE = 0.25;

    /** @brief Names what follows the bias of a convolution. */
    enum class Tail : std::uint8_t
    {
        None,     /**< Nothing. */
        SiLU,     /**< A SiLU. */
        Mish,     /**< A Mish. */
        LeakyReLU /**< A leaky ReLU of K_SLOPE. */
    };

    /** @brief Describes one convolution over a [2, 6, 5, 2] image. */
    struct ConvolutionCase
    {
        const char* name;      /**< The suffix of the test. */
        ConvGeometry geometry; /**< The window. */
        bool has_bias;         /**< Whether a bias is added. */
        Tail tail;             /**< What follows the bias. */
        OpID fused;            /**< The operation the forward becomes. */
    };

    /** @brief Names a row by its suffix. */
    std::string case_name(const ::testing::TestParamInfo<ConvolutionCase>& info)
    {
        return info.param.name;
    }

    /** @brief Returns a square window of @p kernel taps, @p stride and @p padding. */
    ConvGeometry window(std::int64_t kernel, std::int64_t stride, std::int64_t padding)
    {
        ConvGeometry g;
        g.kernel_h = kernel;
        g.kernel_w = kernel;
        g.stride_h = stride;
        g.stride_w = stride;
        g.pad_top = padding;
        g.pad_left = padding;
        return g;
    }

    /** @brief Holds a convolution, a gradient of its rows, and the two gradients it gives. */
    struct Convolution
    {
        Graph::Graph graph;                        /**< The traced nodes. */
        ValueID x = Graph::K_NO_VALUE;             /**< The image. */
        ValueID weight = Graph::K_NO_VALUE;        /**< The filters. */
        ValueID bias = Graph::K_NO_VALUE;          /**< The bias, or no value. */
        ValueID dy = Graph::K_NO_VALUE;            /**< The gradient of the output image. */
        ValueID y = Graph::K_NO_VALUE;             /**< The result of the convolution's tail. */
        ValueID dx = Graph::K_NO_VALUE;            /**< The gradient of the image. */
        ValueID dweight = Graph::K_NO_VALUE;       /**< The gradient of the flattened filters. */
    };

    /** @brief Returns the matrix of windows the traced convolution reads. */
    ValueID windows_of(const Graph::Graph& graph)
    {
        for (const Graph::Node& node : graph.nodes())
        {
            if (node.op == Ops::K_MATMUL.id)
                return node.inputs[0];
        }

        return Graph::K_NO_VALUE;
    }

    /** @brief Emits the forward of @p row into @p traced. */
    void build_forward(Convolution& traced, const ConvolutionCase& row,
                       DType dtype = DType::Float32)
    {
        const GraphBuilder builder(traced.graph);
        const ConvGeometry& g = row.geometry;
        traced.x = builder.input(Shape{2, 6, 5, 2}, "x", dtype);
        traced.weight =
            builder.parameter(Shape{K_FILTERS, g.kernel_h, g.kernel_w, 2}, "weight", dtype);
        if (row.has_bias)
            traced.bias = builder.parameter(Shape{K_FILTERS}, "bias", dtype);
        SA_ASSERT_OK_AND_ASSIGN(traced.y, builder.conv2d(traced.x, traced.weight, traced.bias, g));
        if (row.tail == Tail::SiLU)
        {
            SA_ASSERT_OK_AND_ASSIGN(traced.y, builder.silu(traced.y));
        }
        if (row.tail == Tail::Mish)
        {
            SA_ASSERT_OK_AND_ASSIGN(traced.y, builder.mish(traced.y));
        }
        if (row.tail == Tail::LeakyReLU)
        {
            SA_ASSERT_OK_AND_ASSIGN(traced.y, builder.leaky_relu(traced.y, K_SLOPE));
        }
    }

    /** @brief Emits the two gradients of the convolution as the backward pass writes them. */
    void build_gradients(Convolution& traced, const ConvGeometry& g)
    {
        const GraphBuilder builder(traced.graph);
        const Shape out = traced.graph.value(traced.y).shape;
        const std::int64_t taps = g.kernel_h * g.kernel_w * 2;
        const ValueID cols = windows_of(traced.graph);
        traced.dy = builder.input(out, "dy");
        const Traced rows =
            builder.reshape(traced.dy, Shape{out[0] * out[1] * out[2], K_FILTERS});
        const Traced bank = builder.reshape(traced.weight, Shape{K_FILTERS, taps});
        SA_ASSERT_OK_AND_ASSIGN(
            traced.dx, builder.col2im_with_extents(builder.matmul(rows, bank, false, false),
                                                   Shape{2, 6, 5, 2}, g, out[1], out[2]));
        SA_ASSERT_OK_AND_ASSIGN(traced.dweight, builder.matmul(rows, cols, true, false));
    }

    /** @brief Runs the pass on @p traced with its results observed. */
    std::size_t fuse(Convolution& traced)
    {
        std::vector<ValueID> observed{traced.y};
        for (const ValueID gradient : {traced.dx, traced.dweight})
        {
            if (gradient != Graph::K_NO_VALUE)
                observed.push_back(gradient);
        }

        return Graph::fuse_convolutions(
            traced.graph, SushiRuntime::span<const ValueID>(observed.data(), observed.size()));
    }

    /** @brief Returns how many nodes of @p graph are the operation @p op. */
    std::size_t count(const Graph::Graph& graph, OpID op)
    {
        std::size_t found = 0;
        for (const Graph::Node& node : graph.nodes())
            found += node.op == op ? 1u : 0u;
        return found;
    }

    /** @brief Returns small integers of both signs for the elements of @p value. */
    std::vector<double> integers(const Graph::Graph& graph, ValueID value, std::int64_t seed)
    {
        std::vector<double> elements(
            static_cast<std::size_t>(graph.value(value).shape.num_elements()));
        for (std::size_t at = 0; at < elements.size(); ++at)
            elements[at] =
                static_cast<double>((static_cast<std::int64_t>(at) * 7 + seed) % 11 - 5);
        return elements;
    }

    /** @brief Runs @p traced on the host and appends what it writes to @p results. */
    void evaluate(const Convolution& traced, std::vector<std::vector<double>>& results)
    {
        Graph::HostEvaluator evaluator(traced.graph);
        std::int64_t seed = 1;
        for (const ValueID leaf : {traced.x, traced.weight, traced.bias, traced.dy})
        {
            ++seed;
            if (leaf == Graph::K_NO_VALUE)
                continue;

            SA_EXPECT_OK(evaluator.write(leaf, integers(traced.graph, leaf, seed)));
        }

        SA_EXPECT_OK(evaluator.run());
        for (const ValueID result : {traced.y, traced.dx, traced.dweight})
        {
            SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> values, evaluator.read(result));
            results.push_back(values);
        }
    }

    /** @brief The rows of a convolution whose windows are gathered. */
    const std::vector<ConvolutionCase> K_WINDOWED = {
        {"Plain", window(3, 1, 1), false, Tail::None, Ops::K_CONVOLUTION.id},
        {"Bias", window(3, 1, 1), true, Tail::None, Ops::K_CONVOLUTION.id},
        {"BiasSiLU", window(3, 2, 1), true, Tail::SiLU, Ops::K_CONVOLUTION_SILU.id},
        {"BiasMish", window(3, 1, 1), true, Tail::Mish, Ops::K_CONVOLUTION_MISH.id},
        {"LeakyReLU", window(3, 2, 1), false, Tail::LeakyReLU, Ops::K_CONVOLUTION_LEAKY_RELU.id},
        {"OneTapOfStrideTwo", window(1, 2, 0), true, Tail::None, Ops::K_CONVOLUTION.id}};

    /** @brief Runs one case for each convolution whose windows are gathered. */
    class Small_ConvolutionFusion : public ::testing::TestWithParam<ConvolutionCase>
    {

    };
} // namespace

/** @brief Tests that the forward and both gradients read the image and no matrix of windows. */
TEST_P(Small_ConvolutionFusion, AConvolutionAndItsGradientsReadTheImage)
{
    Convolution traced;
    ASSERT_NO_FATAL_FAILURE(build_forward(traced, GetParam()));
    ASSERT_NO_FATAL_FAILURE(build_gradients(traced, GetParam().geometry));

    const std::size_t written = fuse(traced);

    EXPECT_EQ(written, 3u);
    EXPECT_EQ(count(traced.graph, GetParam().fused), 1u);
    EXPECT_EQ(count(traced.graph, Ops::K_CONVOLUTION_BACKWARD_INPUT.id), 1u);
    EXPECT_EQ(count(traced.graph, Ops::K_CONVOLUTION_BACKWARD_WEIGHT.id), 1u);
    EXPECT_EQ(count(traced.graph, Ops::K_IM2COL.id), 0u);
    EXPECT_EQ(count(traced.graph, Ops::K_COL2IM.id), 0u);
    EXPECT_EQ(count(traced.graph, Ops::K_MATMUL.id), 0u);
}

/** @brief Tests that the rewritten graph writes what the traced one wrote. */
TEST_P(Small_ConvolutionFusion, TheRewrittenGraphGivesTheTracedValues)
{
    Convolution traced;
    ASSERT_NO_FATAL_FAILURE(build_forward(traced, GetParam()));
    ASSERT_NO_FATAL_FAILURE(build_gradients(traced, GetParam().geometry));
    std::vector<std::vector<double>> expected;
    ASSERT_NO_FATAL_FAILURE(evaluate(traced, expected));

    static_cast<void>(fuse(traced));

    std::vector<std::vector<double>> got;
    ASSERT_NO_FATAL_FAILURE(evaluate(traced, got));
    EXPECT_EQ(got, expected);
}

INSTANTIATE_TEST_SUITE_P(, Small_ConvolutionFusion, ::testing::ValuesIn(K_WINDOWED), case_name);

/** @brief Tests that a product over pixels stays when it has nothing to take with it. */
TEST(Small_ConvolutionFusionKept, AProductOverPixelsWithNoBiasStays)
{
    Convolution traced;
    ASSERT_NO_FATAL_FAILURE(build_forward(
        traced, {"", window(1, 1, 0), false, Tail::None, Ops::K_CONVOLUTION.id}));

    EXPECT_EQ(fuse(traced), 0u);
    EXPECT_EQ(count(traced.graph, Ops::K_MATMUL.id), 1u);
}

/** @brief Tests that a product over pixels takes its bias and its activation with it. */
TEST(Small_ConvolutionFusionKept, AProductOverPixelsTakesItsBiasAndActivation)
{
    Convolution traced;
    ASSERT_NO_FATAL_FAILURE(build_forward(
        traced, {"", window(1, 1, 0), true, Tail::SiLU, Ops::K_CONVOLUTION_SILU.id}));

    EXPECT_EQ(fuse(traced), 1u);
    EXPECT_EQ(count(traced.graph, Ops::K_CONVOLUTION_SILU.id), 1u);
    EXPECT_EQ(count(traced.graph, Ops::K_BIAS_ADD.id), 0u);
}

/** @brief Tests that an activation whose operand something else reads stays outside. */
TEST(Small_ConvolutionFusionKept, AnActivationWhoseOperandIsObservedStays)
{
    Convolution traced;
    ASSERT_NO_FATAL_FAILURE(build_forward(
        traced, {"", window(3, 1, 1), true, Tail::SiLU, Ops::K_CONVOLUTION.id}));
    const ValueID before = traced.graph.node(traced.graph.value(traced.y).producer).inputs[0];
    const std::vector<ValueID> observed{before, traced.y};

    Graph::fuse_convolutions(
        traced.graph, SushiRuntime::span<const ValueID>(observed.data(), observed.size()));

    EXPECT_EQ(count(traced.graph, Ops::K_CONVOLUTION.id), 1u);
    EXPECT_EQ(count(traced.graph, Ops::K_SILU.id), 1u);
    EXPECT_NE(traced.graph.value(before).producer, Graph::K_NO_NODE);
}

/** @brief Tests that a matrix of windows something else reads is still written. */
TEST(Small_ConvolutionFusionKept, AnObservedMatrixOfWindowsStays)
{
    Convolution traced;
    ASSERT_NO_FATAL_FAILURE(build_forward(
        traced, {"", window(3, 1, 1), false, Tail::None, Ops::K_CONVOLUTION.id}));
    const std::vector<ValueID> observed{windows_of(traced.graph), traced.y};

    Graph::fuse_convolutions(
        traced.graph, SushiRuntime::span<const ValueID>(observed.data(), observed.size()));

    EXPECT_EQ(count(traced.graph, Ops::K_CONVOLUTION.id), 1u);
    EXPECT_EQ(count(traced.graph, Ops::K_IM2COL.id), 1u);
}

/** @brief Tests that a convolution in HALF reads the image as one in FLOAT32 does. */
TEST(Small_ConvolutionFusionKept, AHalfConvolutionReadsTheImage)
{
    Convolution traced;
    ASSERT_NO_FATAL_FAILURE(
        build_forward(traced, {"", window(3, 1, 1), true, Tail::SiLU, Ops::K_CONVOLUTION_SILU.id},
                      DType::Half));

    EXPECT_EQ(fuse(traced), 1u);
    EXPECT_EQ(count(traced.graph, Ops::K_CONVOLUTION_SILU.id), 1u);
    EXPECT_EQ(traced.graph.value(traced.y).dtype, DType::Half);
}

/** @brief Tests that a convolution in FLOAT64 stays a product. */
TEST(Small_ConvolutionFusionKept, ADoubleConvolutionStays)
{
    Convolution traced;
    ASSERT_NO_FATAL_FAILURE(
        build_forward(traced, {"", window(3, 1, 1), true, Tail::None, Ops::K_CONVOLUTION.id},
                      DType::Float64));

    EXPECT_EQ(fuse(traced), 0u);
    EXPECT_EQ(count(traced.graph, Ops::K_IM2COL.id), 1u);
}
