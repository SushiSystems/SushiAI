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
 * @brief Tests the im2col and col2im task counts and the values of a convolution's training step.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/rematerialise.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/graph/traced.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <support/test_names.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
// SaTest stays reachable inside a TEST_P body; see tests/core/graph/README.md.
namespace SaTest = SushiAI::Test;
using Graph::CompiledStep;
using Graph::GraphBuilder;
using Graph::TensorPool;
using Graph::ValueID;

namespace
{
    /** @brief Holds the batch of the [2, 4, 5, 3] input every case convolves. */
    constexpr int64_t K_BATCH = 2;

    /** @brief Holds the height of the input. */
    constexpr int64_t K_HEIGHT = 4;

    /** @brief Holds the width of the input. */
    constexpr int64_t K_WIDTH = 5;

    /** @brief Holds the channel count of the input. */
    constexpr int64_t K_CHANNELS = 3;

    /** @brief Holds the filter count of the weight. */
    constexpr int64_t K_FILTERS = 4;

    /**
     * @brief Bounds |got - expected| for every result; 4096 unit roundoffs of the element type.
     *
     * A result is a sum of at most 40 products whose magnitudes sum to at most 60, so any order
     * of summation errs by at most 40 * 60 = 2400 unit roundoffs; 4096 is the next power of two.
     */
    template<typename Element>
    constexpr double K_ABSOLUTE_TOLERANCE = 4096.0 * TestSupport::unit_roundoff<Element>();

    /** @brief Describes one convolution geometry: a square window, a stride and a padding. */
    struct ConvolutionKind
    {
        const char* name; /**< @brief Names the kind in a test-parameter name. */
        int64_t kernel;   /**< @brief Holds the window's height and width, in taps. */
        int64_t stride;   /**< @brief Holds the step between windows on both axes. */
        int64_t pad;      /**< @brief Holds the zeros on each side of both axes. */
    };

    /** @brief Holds a 1x1 window of unit stride and no padding. */
    constexpr ConvolutionKind K_POINTWISE = {"Pointwise", 1, 1, 0};

    /** @brief Holds a 3x3 window of unit stride and one zero on each side. */
    constexpr ConvolutionKind K_THREE_STRIDE_ONE = {"ThreeByThreeStrideOne", 3, 1, 1};

    /** @brief Holds a 3x3 window of stride two and one zero on each side. */
    constexpr ConvolutionKind K_THREE_STRIDE_TWO = {"ThreeByThreeStrideTwo", 3, 2, 1};

    /** @brief Names whether the weight gradient reads the forward columns or recomputed ones. */
    enum class ColumnMode : std::uint8_t
    {
        Stored,     /**< @brief No pass runs; the forward column matrix lives to the backward. */
        Recomputed, /**< @brief rematerialise_im2col() runs after differentiation. */
    };

    /** @brief Pairs a kind and a column mode with the im2col and col2im tasks its step records. */
    struct TaskRow
    {
        const char* name;          /**< @brief Names the row in a test-parameter name. */
        ConvolutionKind kind;      /**< @brief Holds the geometry. */
        ColumnMode mode;           /**< @brief Holds the column mode. */
        std::size_t im2col_tasks;  /**< @brief Holds the expected IM2COL task count. */
        std::size_t col2im_tasks;  /**< @brief Holds the expected COL2IM task count. */
    };

    /** @brief Lists each kind in each column mode with the counts the lowering rows imply. */
    const std::array<TaskRow, 6> K_TASK_ROWS = {{
        {"PointwiseStored", K_POINTWISE, ColumnMode::Stored, 0, 0},
        {"PointwiseRecomputed", K_POINTWISE, ColumnMode::Recomputed, 0, 0},
        {"ThreeByThreeStrideOneStored", K_THREE_STRIDE_ONE, ColumnMode::Stored, 1, 1},
        {"ThreeByThreeStrideOneRecomputed", K_THREE_STRIDE_ONE, ColumnMode::Recomputed, 2, 1},
        {"ThreeByThreeStrideTwoStored", K_THREE_STRIDE_TWO, ColumnMode::Stored, 1, 1},
        {"ThreeByThreeStrideTwoRecomputed", K_THREE_STRIDE_TWO, ColumnMode::Recomputed, 2, 1},
    }};

    /** @brief Lists the three kinds, each with its columns stored, for the device. */
    const std::array<ConvolutionKind, 3> K_KINDS = {{
        K_POINTWISE, K_THREE_STRIDE_ONE, K_THREE_STRIDE_TWO,
    }};

    /** @brief Holds the output and the two gradients of one convolution step. */
    struct ConvolutionValues
    {
        std::vector<double> y;  /**< @brief The output, [N, out_h, out_w, F]. */
        std::vector<double> dx; /**< @brief The input gradient, [N, H, W, C]. */
        std::vector<double> dw; /**< @brief The weight gradient, [F, k, k, C]. */
    };

    /** @brief Holds the traced convolution, its loss and its gradients. */
    struct ConvolutionGraph
    {
        Graph::Graph graph;                  /**< @brief Holds the traced graph. */
        ValueID x = Graph::K_NO_VALUE;       /**< @brief Holds the image, a parameter. */
        ValueID w = Graph::K_NO_VALUE;       /**< @brief Holds the [F, k, k, C] weight. */
        ValueID readout = Graph::K_NO_VALUE; /**< @brief Holds the loss weights, one per output. */
        ValueID y = Graph::K_NO_VALUE;       /**< @brief Holds the convolution's output. */
        ValueID dx = Graph::K_NO_VALUE;      /**< @brief Holds the image gradient. */
        ValueID dw = Graph::K_NO_VALUE;      /**< @brief Holds the weight gradient. */
    };

    /** @brief Returns the output extent of @p kind over an axis of @p extent elements. */
    constexpr int64_t output_extent_of(const ConvolutionKind& kind, int64_t extent) noexcept
    {
        return (extent + 2 * kind.pad - kind.kernel) / kind.stride + 1;
    }

    /** @brief Returns the element count of the output of @p kind. */
    constexpr int64_t output_elements_of(const ConvolutionKind& kind) noexcept
    {
        return K_BATCH * output_extent_of(kind, K_HEIGHT) * output_extent_of(kind, K_WIDTH)
             * K_FILTERS;
    }

    /** @brief Returns element i of the image, 1.5 sin(0.7 i). */
    std::vector<double> image_values()
    {
        std::vector<double> values(static_cast<std::size_t>(K_BATCH * K_HEIGHT * K_WIDTH
                                                            * K_CHANNELS));
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = 1.5 * std::sin(0.7 * static_cast<double>(i));
        return values;
    }

    /** @brief Returns element i of the [F, k, k, C] weight of @p kind, 0.4 cos(0.31 i). */
    std::vector<double> weight_values(const ConvolutionKind& kind)
    {
        std::vector<double> values(static_cast<std::size_t>(K_FILTERS * kind.kernel * kind.kernel
                                                            * K_CHANNELS));
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = 0.4 * std::cos(0.31 * static_cast<double>(i));
        return values;
    }

    /** @brief Returns element i of the loss weights of @p kind, cos(0.3 i); dy equals them. */
    std::vector<double> readout_values(const ConvolutionKind& kind)
    {
        std::vector<double> values(static_cast<std::size_t>(output_elements_of(kind)));
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = std::cos(0.3 * static_cast<double>(i));
        return values;
    }

    /**
     * @brief Traces conv2d of @p kind without bias, the loss sum(y * readout) and the gradients
     *        of the image and the weight; runs rematerialise_im2col() when @p mode asks.
     */
    void trace_convolution(ConvolutionGraph& traced, const ConvolutionKind& kind,
                           ColumnMode mode, DType dtype)
    {
        const GraphBuilder builder(traced.graph);

        Graph::ConvGeometry g;
        g.kernel_h = kind.kernel;
        g.kernel_w = kind.kernel;
        g.stride_h = kind.stride;
        g.stride_w = kind.stride;
        g.pad_top = kind.pad;
        g.pad_left = kind.pad;

        traced.x = builder.parameter(Shape{K_BATCH, K_HEIGHT, K_WIDTH, K_CHANNELS}, "x", dtype);
        traced.w = builder.parameter(Shape{K_FILTERS, kind.kernel, kind.kernel, K_CHANNELS}, "w",
                                     dtype);
        SA_ASSERT_OK_AND_ASSIGN(traced.y, builder.conv2d(traced.x, traced.w, Graph::Traced(), g));

        const int64_t outputs = output_elements_of(kind);
        traced.readout = builder.input(Shape{outputs, 1}, "readout", dtype);
        SA_ASSERT_OK_AND_ASSIGN(const ValueID loss,
                                builder.matmul(builder.reshape(traced.y, Shape{1, outputs}),
                                               traced.readout));
        SA_EXPECT_OK(traced.graph.finalise());

        const std::array<ValueID, 2> wrt = {traced.x, traced.w};
        SA_ASSERT_OK_AND_ASSIGN(const std::vector<ValueID> grads,
                                Autograd::differentiate(traced.graph, loss,
                                                        SushiRuntime::span<const ValueID>(
                                                            wrt.data(), wrt.size())));
        traced.dx = grads[0];
        traced.dw = grads[1];

        if (mode == ColumnMode::Recomputed)
            Graph::rematerialise_im2col(traced.graph);
    }

    /** @brief Compiles @p traced on @p backend, runs it once and reads y, dx and dw. */
    void run_convolution(ExecutionBackend& backend, const ConvolutionGraph& traced,
                         const ConvolutionKind& kind, ConvolutionValues& values)
    {
        TensorPool pool(backend.engine());
        SA_EXPECT_OK(pool.materialise_leaves(traced.graph));
        SaTest::write_tensor(pool.tensor(traced.x), image_values());
        SaTest::write_tensor(pool.tensor(traced.w), weight_values(kind));
        SaTest::write_tensor(pool.tensor(traced.readout), readout_values(kind));

        SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompiledStep> step,
                                CompiledStep::compile(backend, traced.graph, pool));
        SA_EXPECT_OK(step->run());

        values.y = SaTest::read_tensor(pool.tensor(traced.y));
        values.dx = SaTest::read_tensor(pool.tensor(traced.dx));
        values.dw = SaTest::read_tensor(pool.tensor(traced.dw));
    }

    /**
     * @brief Returns y, dx and dw of @p kind in double by the direct sum over the window, with
     *        zeros outside the image and dy equal to the loss weights.
     */
    ConvolutionValues direct_convolution(const ConvolutionKind& kind)
    {
        const std::vector<double> x = image_values();
        const std::vector<double> w = weight_values(kind);
        const std::vector<double> dy = readout_values(kind);
        const int64_t out_h = output_extent_of(kind, K_HEIGHT);
        const int64_t out_w = output_extent_of(kind, K_WIDTH);
        const int64_t k = kind.kernel;

        ConvolutionValues expected;
        expected.y.assign(dy.size(), 0.0);
        expected.dx.assign(x.size(), 0.0);
        expected.dw.assign(w.size(), 0.0);

        for (int64_t at = 0; at < output_elements_of(kind) * k * k * K_CHANNELS; ++at)
        {
            const int64_t c = at % K_CHANNELS;
            const int64_t b = at / K_CHANNELS % k;
            const int64_t a = at / (K_CHANNELS * k) % k;
            const int64_t out = at / (K_CHANNELS * k * k);
            const int64_t f = out % K_FILTERS;
            const int64_t col = out / K_FILTERS % out_w;
            const int64_t row = out / (K_FILTERS * out_w) % out_h;
            const int64_t n = out / (K_FILTERS * out_w * out_h);
            const int64_t ih = row * kind.stride - kind.pad + a;
            const int64_t iw = col * kind.stride - kind.pad + b;
            if (ih < 0 || ih >= K_HEIGHT || iw < 0 || iw >= K_WIDTH)
                continue;

            const auto xi = static_cast<std::size_t>(((n * K_HEIGHT + ih) * K_WIDTH + iw)
                                                     * K_CHANNELS + c);
            const auto wi = static_cast<std::size_t>(((f * k + a) * k + b) * K_CHANNELS + c);
            const auto yi = static_cast<std::size_t>(out);
            expected.y[yi] += x[xi] * w[wi];
            expected.dw[wi] += dy[yi] * x[xi];
            expected.dx[xi] += dy[yi] * w[wi];
        }
        return expected;
    }

    /** @brief Compares every element of @p got with @p expected to within @p absolute. */
    void expect_elements(const std::vector<double>& got, const std::vector<double>& expected,
                         double absolute, const char* what)
    {
        ASSERT_EQ(got.size(), expected.size()) << what;

        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(got[i], expected[i], absolute) << what << " at " << i;
    }

    /** @brief Compares y, dx and dw of @p got with those of @p expected. */
    void expect_values(const ConvolutionValues& got, const ConvolutionValues& expected,
                       double absolute)
    {
        expect_elements(got.y, expected.y, absolute, "y");
        expect_elements(got.dx, expected.dx, absolute, "dx");
        expect_elements(got.dw, expected.dw, absolute, "dw");
    }

    /** @brief Returns how many of @p origins name a node of operation @p op. */
    std::size_t tasks_of(const std::vector<std::string>& origins, OpID op)
    {
        const std::string suffix = ":" + std::string(Ops::name_of(op));
        return static_cast<std::size_t>(std::count_if(
            origins.begin(), origins.end(), [&suffix](const std::string& origin)
            {
                return origin.size() > suffix.size()
                    && origin.compare(origin.size() - suffix.size(), suffix.size(), suffix) == 0;
            }));
    }

    /** @brief Compiles @p traced on @p backend and returns the origin of each recorded task. */
    std::vector<std::string> recorded_origins(ExecutionBackend& backend,
                                              const ConvolutionGraph& traced)
    {
        TensorPool pool(backend.engine());
        SA_EXPECT_OK(pool.materialise_leaves(traced.graph));
        Result<std::unique_ptr<CompiledStep>> step =
            CompiledStep::compile(backend, traced.graph, pool);
        SA_EXPECT_OK(step);
        if (!step.has_value())
            return {};
        return step.value()->task_origins();
    }

    /** @brief Runs once per task row on a host backend, which keeps task origins. */
    class Small_ConvolutionTasks : public ::testing::TestWithParam<TaskRow>
    {
        protected:
            /** @brief Holds the host adapter every case compiles on. */
            HostExecutionBackend backend;
    };

    /** @brief Runs once per task row on a host backend, which runs the reference path. */
    class Small_ConvolutionValues : public ::testing::TestWithParam<TaskRow>
    {
        protected:
            /** @brief Holds the host adapter every case compiles and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Runs once per kind on the Engine and the device backend of the program. */
    class Medium_ConvolutionValues : public SaTest::EngineTest,
                                     public ::testing::WithParamInterface<ConvolutionKind>
    {

    };
} // namespace

/** @brief Tests that a step records the im2col and col2im tasks its kind and column mode imply. */
TEST_P(Small_ConvolutionTasks, TheStepRecordsTheIm2colAndCol2imTasksOfItsKindAndMode)
{
    const TaskRow row = GetParam();
    ConvolutionGraph traced;
    ASSERT_NO_FATAL_FAILURE(trace_convolution(traced, row.kind, row.mode, DType::Float64));

    const std::vector<std::string> origins = recorded_origins(backend, traced);
    EXPECT_EQ(tasks_of(origins, Ops::K_IM2COL.id), row.im2col_tasks);
    EXPECT_EQ(tasks_of(origins, Ops::K_COL2IM.id), row.col2im_tasks);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_ConvolutionTasks, ::testing::ValuesIn(K_TASK_ROWS),
    [](const ::testing::TestParamInfo<TaskRow>& info)
    {
        return SaTest::parameter_name(info.param.name);
    });

/** @brief Tests that the host path gives the direct convolution's y, dx and dw in FLOAT64. */
TEST_P(Small_ConvolutionValues, TheHostPathGivesTheDirectConvolution)
{
    const TaskRow row = GetParam();
    ConvolutionGraph traced;
    ASSERT_NO_FATAL_FAILURE(trace_convolution(traced, row.kind, row.mode, DType::Float64));

    ConvolutionValues got;
    ASSERT_NO_FATAL_FAILURE(run_convolution(backend, traced, row.kind, got));
    expect_values(got, direct_convolution(row.kind), K_ABSOLUTE_TOLERANCE<double>);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_ConvolutionValues, ::testing::ValuesIn(K_TASK_ROWS),
    [](const ::testing::TestParamInfo<TaskRow>& info)
    {
        return SaTest::parameter_name(info.param.name);
    });

/** @brief Tests that the device gives the direct convolution in FLOAT32 from stored columns. */
TEST_P(Medium_ConvolutionValues, TheDeviceGivesTheDirectConvolutionFromStoredColumns)
{
    const ConvolutionKind kind = GetParam();
    ConvolutionGraph traced;
    ASSERT_NO_FATAL_FAILURE(trace_convolution(traced, kind, ColumnMode::Stored, DType::Float32));

    ConvolutionValues got;
    ASSERT_NO_FATAL_FAILURE(run_convolution(backend(), traced, kind, got));
    expect_values(got, direct_convolution(kind), K_ABSOLUTE_TOLERANCE<float>);
}

INSTANTIATE_TEST_SUITE_P(
    Kinds, Medium_ConvolutionValues, ::testing::ValuesIn(K_KINDS),
    [](const ::testing::TestParamInfo<ConvolutionKind>& info)
    {
        return SaTest::parameter_name(info.param.name);
    });
