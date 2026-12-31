/**************************************************************************/
/* test_batch_norm.cpp                                                    */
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
 * @file test_batch_norm.cpp
 * @brief Tests the task counts and the values of the batch-normalization lowering rows.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/core/graph/README.md.
namespace SaTest = SushiAI::Test;
using Graph::CompiledStep;
using Graph::GraphBuilder;
using Graph::TensorPool;
using Graph::ValueID;

namespace
{
    /** @brief Holds the batch of the [2, 3, 5, 3] input every case normalises. */
    constexpr int64_t K_BATCH = 2;

    /** @brief Holds the height of the input. */
    constexpr int64_t K_HEIGHT = 3;

    /** @brief Holds the width of the input. */
    constexpr int64_t K_WIDTH = 5;

    /** @brief Holds the channel count of the input. */
    constexpr int64_t K_CHANNELS = 3;

    /** @brief Holds the values one channel is folded over, N * H * W. */
    constexpr std::size_t K_ROWS = static_cast<std::size_t>(K_BATCH * K_HEIGHT * K_WIDTH);

    /** @brief Holds the element count of the input. */
    constexpr std::size_t K_ELEMENTS = K_ROWS * static_cast<std::size_t>(K_CHANNELS);

    /** @brief Holds the layer's epsilon; an argument of the layer, not a tolerance. */
    constexpr double K_EPSILON = 1e-5;

    /** @brief Holds the bound |got - expected| <= absolute + relative * |expected|. */
    struct Tolerance
    {
        double absolute; /**< @brief Holds the term that bounds a result near zero. */
        double relative; /**< @brief Holds the factor applied to the expected magnitude. */
    };

    /**
     * @brief Bounds a FLOAT32 result; 1024 unit roundoffs of float absolute and 256 relative, the
     * smallest powers of two that cover 6e-5 and 1.5e-5 over sums of thirty terms.
     */
    constexpr Tolerance K_FLOAT32_TOLERANCE = {1024.0 * TestSupport::unit_roundoff<float>(),
                                               256.0 * TestSupport::unit_roundoff<float>()};

    /**
     * @brief Bounds a FLOAT64 result; 16384 unit roundoffs of double absolute and 2^24 relative, the
     * smallest powers of two that cover 1e-12 and 1e-9.
     */
    constexpr Tolerance K_FLOAT64_TOLERANCE = {16384.0 * TestSupport::unit_roundoff<double>(),
                                               16777216.0 * TestSupport::unit_roundoff<double>()};

    /** @brief Holds the seven values one forward and one backward batch normalization give. */
    struct BatchNormValues
    {
        std::vector<double> y;        /**< @brief The normalised input, [N, H, W, C]. */
        std::vector<double> mean;     /**< @brief The channel means, [C]. */
        std::vector<double> inv_std;  /**< @brief 1 / sqrt(variance + epsilon), [C]. */
        std::vector<double> variance; /**< @brief The biased channel variances, [C]. */
        std::vector<double> dx;       /**< @brief The input gradient, [N, H, W, C]. */
        std::vector<double> dgamma;   /**< @brief The scale gradient, [C]. */
        std::vector<double> dbeta;    /**< @brief The shift gradient, [C]. */
    };

    /** @brief Holds the traced forward and gradient of one batch normalization. */
    struct BatchNormGraph
    {
        Graph::Graph graph;            /**< @brief Holds the traced graph. */
        ValueID x = Graph::K_NO_VALUE;     /**< @brief Holds the input leaf. */
        ValueID gamma = Graph::K_NO_VALUE; /**< @brief Holds the scale leaf. */
        ValueID beta = Graph::K_NO_VALUE;  /**< @brief Holds the shift leaf. */
        ValueID dy = Graph::K_NO_VALUE;    /**< @brief Holds the output-gradient leaf. */
        Graph::BatchNormResult forward{};  /**< @brief Holds the values BATCHNORM2D writes. */
        Graph::BatchNormGrads backward{};  /**< @brief Holds the values of the gradient node. */
    };

    /** @brief Returns element i of the input: channel c centred near 10 * c, spread by a sine. */
    std::vector<double> input_values()
    {
        std::vector<double> values(K_ELEMENTS);
        for (std::size_t i = 0; i < K_ELEMENTS; ++i)
        {
            const double channel = static_cast<double>(i % K_CHANNELS);
            values[i] = 10.0 * channel + 3.0 * std::sin(0.7 * static_cast<double>(i));
        }
        return values;
    }

    /** @brief Returns element i of the output gradient, cos(0.3 i). */
    std::vector<double> gradient_values()
    {
        std::vector<double> values(K_ELEMENTS);
        for (std::size_t i = 0; i < K_ELEMENTS; ++i)
            values[i] = std::cos(0.3 * static_cast<double>(i));
        return values;
    }

    /** @brief Returns the scale of each channel. */
    std::vector<double> gamma_values()
    {
        return {1.5, -0.5, 2.0};
    }

    /** @brief Returns the shift of each channel. */
    std::vector<double> beta_values()
    {
        return {0.25, 1.0, -3.0};
    }

    /** @brief Traces BATCHNORM2D in @p dtype and its gradient over a [2, 3, 5, 3] input. */
    void trace_batch_norm(BatchNormGraph& traced, DType dtype)
    {
        const GraphBuilder builder(traced.graph);
        const Shape image{K_BATCH, K_HEIGHT, K_WIDTH, K_CHANNELS};

        traced.x = builder.input(image, "x", dtype);
        traced.gamma = builder.input(Shape{K_CHANNELS}, "gamma", dtype);
        traced.beta = builder.input(Shape{K_CHANNELS}, "beta", dtype);
        SA_ASSERT_OK_AND_ASSIGN(traced.forward,
                                builder.batchnorm2d(traced.x, traced.gamma, traced.beta,
                                                    K_EPSILON));

        traced.dy = builder.input(image, "dy", dtype);
        SA_ASSERT_OK_AND_ASSIGN(traced.backward,
                                builder.batchnorm2d_backward(traced.dy, traced.x, traced.gamma,
                                                             traced.forward.saved_mean,
                                                             traced.forward.saved_inv_std));
    }

    /** @brief Compiles @p traced on @p backend, runs it once and reads the seven values. */
    void run_batch_norm(ExecutionBackend& backend, const BatchNormGraph& traced,
                        BatchNormValues& values)
    {
        TensorPool pool(backend.engine());
        SA_EXPECT_OK(pool.materialise_leaves(traced.graph));
        SaTest::write_tensor(pool.tensor(traced.x), input_values());
        SaTest::write_tensor(pool.tensor(traced.gamma), gamma_values());
        SaTest::write_tensor(pool.tensor(traced.beta), beta_values());
        SaTest::write_tensor(pool.tensor(traced.dy), gradient_values());

        SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompiledStep> step,
                                CompiledStep::compile(backend, traced.graph, pool));
        SA_EXPECT_OK(step->run());

        values.y = SaTest::read_tensor(pool.tensor(traced.forward.output));
        values.mean = SaTest::read_tensor(pool.tensor(traced.forward.saved_mean));
        values.inv_std = SaTest::read_tensor(pool.tensor(traced.forward.saved_inv_std));
        values.variance = SaTest::read_tensor(pool.tensor(traced.forward.batch_variance));
        values.dx = SaTest::read_tensor(pool.tensor(traced.backward.dx));
        values.dgamma = SaTest::read_tensor(pool.tensor(traced.backward.dgamma));
        values.dbeta = SaTest::read_tensor(pool.tensor(traced.backward.dbeta));
    }

    /**
     * @brief Returns the seven values in double, by the unfused definition: the channel mean,
     *        the biased variance, x_hat = (x - mean) * inv_std, y = gamma * x_hat + beta, and
     *        dx = gamma * inv_std * (dy - (dbeta + x_hat * dgamma) / rows).
     */
    BatchNormValues unfused_batch_norm()
    {
        const std::vector<double> x = input_values();
        const std::vector<double> dy = gradient_values();
        const std::vector<double> gamma = gamma_values();
        const std::vector<double> beta = beta_values();
        const std::size_t channels = static_cast<std::size_t>(K_CHANNELS);
        const double rows = static_cast<double>(K_ROWS);

        BatchNormValues expected;
        expected.mean.assign(channels, 0.0);
        expected.variance.assign(channels, 0.0);
        expected.inv_std.assign(channels, 0.0);
        expected.dgamma.assign(channels, 0.0);
        expected.dbeta.assign(channels, 0.0);
        expected.y.assign(K_ELEMENTS, 0.0);
        expected.dx.assign(K_ELEMENTS, 0.0);

        for (std::size_t i = 0; i < K_ELEMENTS; ++i)
            expected.mean[i % channels] += x[i] / rows;
        for (std::size_t i = 0; i < K_ELEMENTS; ++i)
        {
            const double deviation = x[i] - expected.mean[i % channels];
            expected.variance[i % channels] += deviation * deviation / rows;
        }
        for (std::size_t c = 0; c < channels; ++c)
            expected.inv_std[c] = 1.0 / std::sqrt(expected.variance[c] + K_EPSILON);

        std::vector<double> x_hat(K_ELEMENTS);
        for (std::size_t i = 0; i < K_ELEMENTS; ++i)
        {
            const std::size_t c = i % channels;
            x_hat[i] = (x[i] - expected.mean[c]) * expected.inv_std[c];
            expected.y[i] = gamma[c] * x_hat[i] + beta[c];
            expected.dbeta[c] += dy[i];
            expected.dgamma[c] += dy[i] * x_hat[i];
        }
        for (std::size_t i = 0; i < K_ELEMENTS; ++i)
        {
            const std::size_t c = i % channels;
            expected.dx[i] = gamma[c] * expected.inv_std[c]
                           * (dy[i] - (expected.dbeta[c] + x_hat[i] * expected.dgamma[c]) / rows);
        }
        return expected;
    }

    /** @brief Compares every element of @p got with @p expected under @p tolerance. */
    void expect_elements(const std::vector<double>& got, const std::vector<double>& expected,
                         const Tolerance& tolerance, const char* what)
    {
        ASSERT_EQ(got.size(), expected.size()) << what;

        for (std::size_t i = 0; i < expected.size(); ++i)
        {
            const double bound = tolerance.absolute + tolerance.relative * std::abs(expected[i]);
            EXPECT_NEAR(got[i], expected[i], bound) << what << " at " << i;
        }
    }

    /** @brief Compares all seven values of @p got with those of @p expected. */
    void expect_values(const BatchNormValues& got, const BatchNormValues& expected,
                       const Tolerance& tolerance)
    {
        expect_elements(got.y, expected.y, tolerance, "y");
        expect_elements(got.mean, expected.mean, tolerance, "mean");
        expect_elements(got.inv_std, expected.inv_std, tolerance, "inv_std");
        expect_elements(got.variance, expected.variance, tolerance, "variance");
        expect_elements(got.dx, expected.dx, tolerance, "dx");
        expect_elements(got.dgamma, expected.dgamma, tolerance, "dgamma");
        expect_elements(got.dbeta, expected.dbeta, tolerance, "dbeta");
    }

    /** @brief Returns how many of @p origins name node @p node of operation @p op. */
    std::size_t tasks_of(const std::vector<std::string>& origins, Graph::NodeID node, OpID op)
    {
        const std::string label = std::to_string(node) + ":" + std::string(Ops::name_of(op));
        return static_cast<std::size_t>(std::count(origins.begin(), origins.end(), label));
    }

    /** @brief Compiles @p traced on @p backend and returns the origin of each recorded task. */
    std::vector<std::string> recorded_origins(ExecutionBackend& backend,
                                              const BatchNormGraph& traced)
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

    /** @brief Provides a host backend, which runs the reference path and keeps task origins. */
    class Small_FusedBatchNorm : public ::testing::Test
    {
        protected:
            /** @brief Holds the host adapter every case compiles and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Provides the Engine and the device backend of the program. */
    class Medium_FusedBatchNorm : public SaTest::EngineTest
    {

    };
} // namespace

/** @brief Tests that the forward node of a batch normalization records two tasks. */
TEST_F(Small_FusedBatchNorm, TheForwardRecordsTwoTasks)
{
    BatchNormGraph traced;
    ASSERT_NO_FATAL_FAILURE(trace_batch_norm(traced, DType::Float64));

    const Graph::NodeID forward = traced.graph.value(traced.forward.output).producer;
    EXPECT_EQ(tasks_of(recorded_origins(backend, traced), forward, Ops::K_BATCHNORM2D.id), 2u);
}

/** @brief Tests that the gradient node of a batch normalization records two tasks. */
TEST_F(Small_FusedBatchNorm, TheBackwardRecordsTwoTasks)
{
    BatchNormGraph traced;
    ASSERT_NO_FATAL_FAILURE(trace_batch_norm(traced, DType::Float64));

    const Graph::NodeID backward = traced.graph.value(traced.backward.dx).producer;
    EXPECT_EQ(tasks_of(recorded_origins(backend, traced), backward,
                       Ops::K_BATCHNORM2D_BACKWARD.id),
              2u);
}

/** @brief Tests that the host path gives the unfused values of both passes in FLOAT64. */
TEST_F(Small_FusedBatchNorm, TheHostPathMatchesTheUnfusedComputation)
{
    BatchNormGraph traced;
    ASSERT_NO_FATAL_FAILURE(trace_batch_norm(traced, DType::Float64));

    BatchNormValues got;
    ASSERT_NO_FATAL_FAILURE(run_batch_norm(backend, traced, got));
    expect_values(got, unfused_batch_norm(), K_FLOAT64_TOLERANCE);
}

/** @brief Tests that the device gives the unfused values of both passes in FLOAT32. */
TEST_F(Medium_FusedBatchNorm, TheDeviceMatchesTheUnfusedComputation)
{
    BatchNormGraph traced;
    ASSERT_NO_FATAL_FAILURE(trace_batch_norm(traced, DType::Float32));

    BatchNormValues got;
    ASSERT_NO_FATAL_FAILURE(run_batch_norm(backend(), traced, got));
    expect_values(got, unfused_batch_norm(), K_FLOAT32_TOLERANCE);
}

/**
 * @brief Tests that a mean a thousand times the deviation leaves the variance its digits.
 *
 * Channel values are 1024 plus or minus 1, 1/2 and 1/4 for the three channels, so the variances are
 * exactly 1, 1/4 and 1/16.
 */
TEST_F(Medium_FusedBatchNorm, AMeanFarAboveTheDeviationKeepsTheVariance)
{
    BatchNormGraph traced;
    ASSERT_NO_FATAL_FAILURE(trace_batch_norm(traced, DType::Float32));
    TensorPool pool(backend().engine());
    SA_EXPECT_OK(pool.materialise_leaves(traced.graph));
    std::vector<double> x(K_ELEMENTS);
    for (std::size_t i = 0; i < K_ELEMENTS; ++i)
    {
        const std::size_t channel = i % static_cast<std::size_t>(K_CHANNELS);
        const std::size_t row = i / static_cast<std::size_t>(K_CHANNELS);
        x[i] = 1024.0
             + (row % 2 == 0 ? 1.0 : -1.0) / static_cast<double>(std::size_t{1} << channel);
    }
    SaTest::write_tensor(pool.tensor(traced.x), x);
    SaTest::write_tensor(pool.tensor(traced.gamma), gamma_values());
    SaTest::write_tensor(pool.tensor(traced.beta), beta_values());
    SaTest::write_tensor(pool.tensor(traced.dy), gradient_values());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompiledStep> step,
                            CompiledStep::compile(backend(), traced.graph, pool));
    SA_EXPECT_OK(step->run());

    const Tolerance rounding{0.0, 4.0 * TestSupport::unit_roundoff<float>()};
    expect_elements(SaTest::read_tensor(pool.tensor(traced.forward.saved_mean)),
                    {1024.0, 1024.0, 1024.0}, rounding, "mean");
    expect_elements(SaTest::read_tensor(pool.tensor(traced.forward.batch_variance)),
                    {1.0, 0.25, 0.0625}, rounding, "variance");
}
