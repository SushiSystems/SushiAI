/**************************************************************************/
/* test_batch_norm_activation.cpp                                         */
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
 * @file test_batch_norm_activation.cpp
 * @brief Tests the values of a batch normalisation that computes its activation, and its gradient.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/lowering/norm.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/batch_norm_fusion.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/host_evaluator.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using Graph::GraphBuilder;
using Graph::ValueID;

namespace
{
    /** @brief Holds the epsilon of the normalisation. */
    constexpr double K_EPSILON = 1e-3;

    /** @brief Holds the slope of the leaky ReLU, exact in binary. */
    constexpr double K_SLOPE = 0.125;

    /** @brief Holds the channels of the image. */
    constexpr std::size_t K_CHANNELS = 20;

    /** @brief Holds the leaves of a trace: the image, the scales, the shifts and a gradient. */
    constexpr std::size_t K_LEAVES = 4;

    /** @brief Returns the shape of an image whose channels a device folds in several parts. */
    Shape image_shape()
    {
        return Shape{2, 40, 40, static_cast<std::int64_t>(K_CHANNELS)};
    }

    /** @brief Bounds a value against the largest of its tensor: 256 roundoffs of its type. */
    constexpr double K_FLOAT32_TOLERANCE = 256.0 * TestSupport::unit_roundoff<float>();

    /** @brief Bounds a FLOAT64 value in the same way: 4096 roundoffs over sums of 3200 terms. */
    constexpr double K_FLOAT64_TOLERANCE = 4096.0 * TestSupport::unit_roundoff<double>();

    /** @brief Names the tensors a case compares, in the order of results(). */
    constexpr const char* K_RESULT_NAMES[] = {"y",  "mean",   "inv_std", "variance",
                                              "dx", "dgamma", "dbeta"};

    /** @brief Holds one normalisation and its gradient, fused with an activation. */
    struct FusedNorm
    {
        Graph::Graph graph;                /**< The two fused nodes. */
        ValueID x = Graph::K_NO_VALUE;     /**< The image. */
        ValueID gamma = Graph::K_NO_VALUE; /**< The scales. */
        ValueID beta = Graph::K_NO_VALUE;  /**< The shifts. */
        ValueID dy = Graph::K_NO_VALUE;    /**< The gradient of the activated image. */
        Graph::BatchNormResult norm{};     /**< What the normalisation wrote before the pass. */
        ValueID y = Graph::K_NO_VALUE;     /**< The activated image. */
        Graph::BatchNormGrads gradients{}; /**< The three gradients. */

        /** @brief Lists what the two nodes write. */
        [[nodiscard]] std::vector<ValueID> results() const
        {
            return {y, norm.saved_mean, norm.saved_inv_std, norm.batch_variance, gradients.dx,
                    gradients.dgamma, gradients.dbeta};
        }
    };

    /** @brief Traces the case in @p dtype and fuses it; @p slope 0 names a SiLU. */
    void trace_fused(FusedNorm& traced, double slope, DType dtype)
    {
        const GraphBuilder builder(traced.graph);
        const Shape channels{static_cast<std::int64_t>(K_CHANNELS)};
        traced.x = builder.input(image_shape(), "x", dtype);
        traced.gamma = builder.input(channels, "gamma", dtype);
        traced.beta = builder.input(channels, "beta", dtype);
        traced.dy = builder.input(image_shape(), "dy", dtype);
        SA_ASSERT_OK_AND_ASSIGN(
            traced.norm, builder.batchnorm2d(traced.x, traced.gamma, traced.beta, K_EPSILON));
        SA_ASSERT_OK_AND_ASSIGN(traced.y, slope == 0.0
                                              ? builder.silu(traced.norm.output)
                                              : builder.leaky_relu(traced.norm.output, slope));

        Graph::Attributes attributes;
        attributes.values[0] = slope;
        const OpID backward =
            slope == 0.0 ? Ops::K_SILU_BACKWARD.id : Ops::K_LEAKY_RELU_BACKWARD.id;
        SA_ASSERT_OK_AND_ASSIGN(
            traced.gradients,
            builder.batchnorm2d_backward(
                builder.activation_backward(backward, traced.dy,
                                            slope == 0.0 ? traced.norm.output : traced.y,
                                            attributes),
                traced.x, traced.gamma, traced.norm.saved_mean, traced.norm.saved_inv_std));

        const std::vector<ValueID> observed = traced.results();
        ASSERT_EQ(Graph::fuse_batch_norms(traced.graph, SushiRuntime::span<const ValueID>(
                                                            observed.data(), observed.size())),
                  1u);
        ASSERT_EQ(traced.graph.node_count(), K_LEAVES + 2u);
    }

    /** @brief Returns the image: channel c near c - 10, spread by a sine of its element. */
    std::vector<double> image_values()
    {
        std::vector<double> values(
            static_cast<std::size_t>(image_shape().num_elements()));
        for (std::size_t at = 0; at < values.size(); ++at)
            values[at] = static_cast<double>(static_cast<float>(
                static_cast<double>(at % K_CHANNELS) - 10.0
                + 2.0 * std::sin(0.7 * static_cast<double>(at))));
        return values;
    }

    /** @brief Returns the gradient of the activated image. */
    std::vector<double> gradient_values()
    {
        std::vector<double> values(
            static_cast<std::size_t>(image_shape().num_elements()));
        for (std::size_t at = 0; at < values.size(); ++at)
            values[at] =
                static_cast<double>(static_cast<float>(std::cos(0.3 * static_cast<double>(at))));
        return values;
    }

    /** @brief Returns the scales, both signs among them and exact in binary. */
    std::vector<double> scale_values()
    {
        std::vector<double> values(K_CHANNELS);
        for (std::size_t c = 0; c < K_CHANNELS; ++c)
            values[c] = 0.25 * static_cast<double>(c) - 1.125;
        return values;
    }

    /** @brief Returns the shifts, exact in binary. */
    std::vector<double> shift_values()
    {
        std::vector<double> values(K_CHANNELS);
        for (std::size_t c = 0; c < K_CHANNELS; ++c)
            values[c] = 0.5 - 0.0625 * static_cast<double>(c);
        return values;
    }

    /** @brief Returns the activation at @p x; @p slope 0 names a SiLU. */
    double activate(double x, double slope)
    {
        if (slope == 0.0)
            return x / (1.0 + std::exp(-x));
        return x > 0.0 ? x : slope * x;
    }

    /** @brief Returns the derivative of activate() at @p x. */
    double activation_slope(double x, double slope)
    {
        if (slope != 0.0)
            return x > 0.0 ? 1.0 : slope;
        const double grown = 1.0 + std::exp(-x);
        return 1.0 / grown + x * std::exp(-x) / (grown * grown);
    }

    /** @brief Returns results() in double by the definition of the unfused nodes. */
    std::vector<std::vector<double>> defined_values(double slope)
    {
        const std::vector<double> x = image_values();
        const std::vector<double> dz = gradient_values();
        const std::vector<double> gamma = scale_values();
        const std::vector<double> beta = shift_values();
        const double rows = static_cast<double>(x.size() / K_CHANNELS);
        std::vector<double> y(x.size());
        std::vector<double> dx(x.size());
        std::vector<double> means;
        std::vector<double> inverses;
        std::vector<double> variances;
        std::vector<double> dgamma;
        std::vector<double> dbeta;

        for (std::size_t c = 0; c < K_CHANNELS; ++c)
        {
            double mean = 0.0;
            for (std::size_t at = c; at < x.size(); at += K_CHANNELS)
                mean += x[at] / rows;
            double variance = 0.0;
            for (std::size_t at = c; at < x.size(); at += K_CHANNELS)
                variance += (x[at] - mean) * (x[at] - mean) / rows;
            const double inverse = 1.0 / std::sqrt(variance + K_EPSILON);

            double sum = 0.0;
            double product = 0.0;
            for (std::size_t at = c; at < x.size(); at += K_CHANNELS)
            {
                const double x_hat = (x[at] - mean) * inverse;
                const double inner = gamma[c] * x_hat + beta[c];
                y[at] = activate(inner, slope);
                dx[at] = dz[at] * activation_slope(inner, slope);
                sum += dx[at];
                product += dx[at] * x_hat;
            }
            for (std::size_t at = c; at < x.size(); at += K_CHANNELS)
                dx[at] = gamma[c] * inverse
                       * (dx[at] - (sum + (x[at] - mean) * inverse * product) / rows);

            means.push_back(mean);
            inverses.push_back(inverse);
            variances.push_back(variance);
            dgamma.push_back(product);
            dbeta.push_back(sum);
        }
        return {y, means, inverses, variances, dx, dgamma, dbeta};
    }

    /** @brief Compiles @p traced on @p backend, runs it and reads results(). */
    void run_step(ExecutionBackend& backend, const FusedNorm& traced,
                  std::vector<std::vector<double>>& got)
    {
        Graph::TensorPool pool(backend.engine());
        SA_EXPECT_OK(pool.materialise_leaves(traced.graph));
        SaTest::write_tensor(pool.tensor(traced.x), image_values());
        SaTest::write_tensor(pool.tensor(traced.gamma), scale_values());
        SaTest::write_tensor(pool.tensor(traced.beta), shift_values());
        SaTest::write_tensor(pool.tensor(traced.dy), gradient_values());
        SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Graph::CompiledStep> step,
                                Graph::CompiledStep::compile(backend, traced.graph, pool));
        SA_EXPECT_OK(step->run());

        for (const ValueID value : traced.results())
            got.push_back(SaTest::read_tensor(pool.tensor(value)));
    }

    /** @brief Expects each tensor of @p got within @p tolerance of the largest value of its own. */
    void expect_defined_values(const std::vector<std::vector<double>>& got, double slope,
                               double tolerance)
    {
        const std::vector<std::vector<double>> expected = defined_values(slope);
        ASSERT_EQ(got.size(), expected.size());
        for (std::size_t result = 0; result < expected.size(); ++result)
        {
            double largest = 0.0;
            for (const double value : expected[result])
                largest = std::max(largest, std::abs(value));
            ASSERT_EQ(got[result].size(), expected[result].size()) << K_RESULT_NAMES[result];
            for (std::size_t at = 0; at < expected[result].size(); ++at)
                ASSERT_NEAR(got[result][at], expected[result][at], tolerance * largest)
                    << K_RESULT_NAMES[result] << " at " << at;
        }
    }

    /** @brief Runs each activation, by its slope, where no device is needed. */
    class Small_BatchNormActivation : public ::testing::TestWithParam<double>
    {

    };

    /** @brief Runs each activation, by its slope, on the device. */
    class Medium_BatchNormActivation : public SaTest::EngineTest,
                                       public ::testing::WithParamInterface<double>
    {

    };

    /** @brief Names a row by its activation. */
    std::string activation_name(const ::testing::TestParamInfo<double>& info)
    {
        return info.param == 0.0 ? "SiLU" : "LeakyReLU";
    }
} // namespace

/** @brief Tests that the reference kernels compute the seven results by their definition. */
TEST_P(Small_BatchNormActivation, TheHostKernelsMatchTheDefinition)
{
    HostExecutionBackend backend;
    FusedNorm traced;
    ASSERT_NO_FATAL_FAILURE(trace_fused(traced, GetParam(), DType::Float64));

    std::vector<std::vector<double>> got;
    ASSERT_NO_FATAL_FAILURE(run_step(backend, traced, got));
    expect_defined_values(got, GetParam(), K_FLOAT64_TOLERANCE);
}

/** @brief Tests that the rules of HostEvaluator compute the seven results by their definition. */
TEST_P(Small_BatchNormActivation, TheHostRulesMatchTheDefinition)
{
    FusedNorm traced;
    ASSERT_NO_FATAL_FAILURE(trace_fused(traced, GetParam(), DType::Float64));

    Graph::HostEvaluator evaluator(traced.graph);
    SA_EXPECT_OK(evaluator.write(traced.x, image_values()));
    SA_EXPECT_OK(evaluator.write(traced.gamma, scale_values()));
    SA_EXPECT_OK(evaluator.write(traced.beta, shift_values()));
    SA_EXPECT_OK(evaluator.write(traced.dy, gradient_values()));
    SA_EXPECT_OK(evaluator.run());
    std::vector<std::vector<double>> got;
    for (const ValueID value : traced.results())
    {
        SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> values, evaluator.read(value));
        got.push_back(values);
    }
    expect_defined_values(got, GetParam(), K_FLOAT64_TOLERANCE);
}

INSTANTIATE_TEST_SUITE_P(, Small_BatchNormActivation, ::testing::Values(0.0, K_SLOPE),
                         activation_name);

/** @brief Tests that the device computes the seven results by their definition. */
TEST_P(Medium_BatchNormActivation, TheDeviceMatchesTheDefinition)
{
    FusedNorm traced;
    ASSERT_NO_FATAL_FAILURE(trace_fused(traced, GetParam(), DType::Float32));

    std::vector<std::vector<double>> got;
    ASSERT_NO_FATAL_FAILURE(run_step(backend(), traced, got));
    expect_defined_values(got, GetParam(), K_FLOAT32_TOLERANCE);
}

INSTANTIATE_TEST_SUITE_P(, Medium_BatchNormActivation, ::testing::Values(0.0, K_SLOPE),
                         activation_name);
