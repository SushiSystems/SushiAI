/**************************************************************************/
/* test_free_class_loss.cpp                                               */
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
 * @file test_free_class_loss.cpp
 * @brief Tests the values and the gradients of the anchor-free class losses.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/vision/training/free_class_loss.hpp>
#include <SushiAI/vision/training/free_class_loss_choice.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
using Graph::GraphBuilder;
using Graph::ValueID;
using Vision::Training::FreeClassLoss;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Bounds the difference of the graph and the host, both in double. */
    constexpr double K_TOLERANCE = 16777216.0 * TestSupport::unit_roundoff<double>();

    /** @brief Holds two anchors of two classes; anchor 0 is a positive of class 0. */
    const std::vector<double> K_LOGITS = {0.3, -1.2, 0.8, 0.1};
    const std::vector<double> K_TARGETS = {0.7, 0.0, 0.0, 0.0};

    double sigmoid(double x)
    {
        return 1.0 / (1.0 + std::exp(-x));
    }

    double softplus(double x)
    {
        return std::log1p(std::exp(x));
    }

    /** @brief Returns the sigmoid cross entropy of logit @p x against target @p t. */
    double cross_entropy(double x, double t)
    {
        return softplus(x) - x * t;
    }

    /** @brief Holds the summed terms and their gradient with respect to the logits. */
    struct Evaluation
    {
        double sum = 0.0;
        std::vector<double> gradient;
    };

    /** @brief Names what an evaluation sums the terms with. */
    enum class Summed : std::uint8_t
    {
        ByTheTest, /**< emit(), its terms summed by primitive operations. */
        ByTheLoss, /**< emit_sum(), with the weights K_WEIGHTS. */
    };

    /** @brief Holds a weight for each term. */
    const std::vector<double> K_WEIGHTS = {2.0, 0.5, 1.5, 3.0};

    /** @brief Builds, differentiates and runs the sum of @p loss at K_LOGITS. */
    Evaluation evaluate(ExecutionBackend& backend, const FreeClassLoss& loss,
                        const std::vector<double>& quality, Summed summed = Summed::ByTheTest)
    {
        Graph::Graph graph;
        const GraphBuilder builder(graph);
        const Shape values{1, 1, 2, 2};
        const ValueID logits = builder.parameter(values, "logits", DType::Float64);
        const ValueID targets = builder.input(values, "targets", DType::Float64);
        const ValueID iou = builder.input(Shape{1, 1, 2}, "quality", DType::Float64);
        const ValueID weights = builder.input(values, "weights", DType::Float64);
        const Graph::Traced sum =
            summed == Summed::ByTheLoss
                ? loss.emit_sum(builder, graph, logits, targets, iou, weights)
                : builder.sum_rows(builder.reshape(
                      loss.emit(builder, graph, logits, targets, iou), Shape{4, 1}));
        const ValueID total = Graph::Traced(sum).value();
        const std::vector<ValueID> wrt = {logits};
        const std::vector<ValueID> gradients =
            Autograd::differentiate(graph, total,
                                    SushiRuntime::span<const ValueID>(wrt.data(), wrt.size()))
                .value();

        Graph::TensorPool pool(backend.engine());
        SA_EXPECT_OK(pool.materialise_leaves(graph));
        Result<std::unique_ptr<Graph::CompiledStep>> compiled =
            Graph::CompiledStep::compile(backend, graph, pool);
        SA_EXPECT_OK(compiled);
        if (!compiled.has_value())
            return {};

        SaTest::write_tensor(pool.tensor(logits), K_LOGITS);
        SaTest::write_tensor(pool.tensor(targets), K_TARGETS);
        SaTest::write_tensor(pool.tensor(iou), quality);
        SaTest::write_tensor(pool.tensor(weights), K_WEIGHTS);
        SA_EXPECT_OK(compiled.value()->run());

        Evaluation result;
        result.sum = SaTest::read_tensor(pool.tensor(total))[0];
        const std::vector<double> gradient = SaTest::read_tensor(pool.tensor(gradients[0]));
        result.gradient.assign(gradient.begin(), gradient.end());
        return result;
    }

    /** @brief Returns the loss the "objective" text @p text states. */
    std::shared_ptr<const FreeClassLoss> loss_of(const char* text)
    {
        const Config::Value section = Config::parse_json(text, "<test>").value();
        return Vision::Training::read_free_class_loss(section).value();
    }

    /** @brief Checks @p actual against @p expected element by element. */
    void expect_near(const std::vector<double>& actual, const std::vector<double>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t at = 0; at < expected.size(); ++at)
            EXPECT_NEAR(actual[at], expected[at], K_TOLERANCE) << "element " << at;
    }

    class Medium_FreeClassLoss : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that the default term is the cross entropy against the task-aligned score. */
TEST_F(Medium_FreeClassLoss, TheAssignedLossIsTheCrossEntropyAgainstTheScores)
{
    const Evaluation result = evaluate(backend(), *loss_of(R"({})"), {0.6, 0.9});

    double sum = 0.0;
    std::vector<double> gradient;
    for (std::size_t at = 0; at < K_LOGITS.size(); ++at)
    {
        sum += cross_entropy(K_LOGITS[at], K_TARGETS[at]);
        gradient.push_back(sigmoid(K_LOGITS[at]) - K_TARGETS[at]);
    }
    EXPECT_NEAR(result.sum, sum, K_TOLERANCE);
    expect_near(result.gradient, gradient);
}

/** @brief Tests that the default sum weighs each cross entropy and its gradient. */
TEST_F(Medium_FreeClassLoss, TheAssignedSumWeighsEachTerm)
{
    const Evaluation result =
        evaluate(backend(), *loss_of(R"({})"), {0.6, 0.9}, Summed::ByTheLoss);

    double sum = 0.0;
    std::vector<double> gradient;
    for (std::size_t at = 0; at < K_LOGITS.size(); ++at)
    {
        sum += K_WEIGHTS[at] * cross_entropy(K_LOGITS[at], K_TARGETS[at]);
        gradient.push_back(K_WEIGHTS[at] * (sigmoid(K_LOGITS[at]) - K_TARGETS[at]));
    }
    EXPECT_NEAR(result.sum, sum, K_TOLERANCE);
    expect_near(result.gradient, gradient);
}

/** @brief Tests that a loss without a sum of its own weighs the terms it emits. */
TEST_F(Medium_FreeClassLoss, TheVarifocalSumWeighsTheTermsItEmits)
{
    const char* const varifocal = R"({"class_loss": {"type": "varifocal", "gamma": 0.0}})";
    const double alpha = 0.75;

    const Evaluation result =
        evaluate(backend(), *loss_of(varifocal), {0.6, 0.9}, Summed::ByTheLoss);

    const double positive = 0.6 * cross_entropy(K_LOGITS[0], 0.6);
    double sum = K_WEIGHTS[0] * positive;
    for (std::size_t at = 1; at < K_LOGITS.size(); ++at)
        sum += K_WEIGHTS[at] * alpha * cross_entropy(K_LOGITS[at], 0.0);
    EXPECT_NEAR(result.sum, sum, K_TOLERANCE);
}

/** @brief Tests that varifocal weighs a positive by its IoU and a negative by its score. */
TEST_F(Medium_FreeClassLoss, VarifocalWeighsAPositiveByItsQualityAndANegativeByItsScore)
{
    const Evaluation result = evaluate(
        backend(), *loss_of(R"({"class_loss": {"type": "varifocal"}})"), {0.6, 0.9});

    const double q = 0.6;
    double sum = q * cross_entropy(K_LOGITS[0], q);
    std::vector<double> gradient = {q * (sigmoid(K_LOGITS[0]) - q)};
    for (std::size_t at = 1; at < K_LOGITS.size(); ++at)
    {
        const double x = K_LOGITS[at];
        const double p = sigmoid(x);
        sum += 0.75 * p * p * softplus(x);
        gradient.push_back(0.75 * p * p * (2.0 * (1.0 - p) * softplus(x) + p));
    }
    EXPECT_NEAR(result.sum, sum, K_TOLERANCE);
    expect_near(result.gradient, gradient);
}

/** @brief Tests that MAL targets q^gamma and passes no gradient through the negative weight. */
TEST_F(Medium_FreeClassLoss, MatchabilityTargetsTheQualityPowerWithADetachedNegativeWeight)
{
    const Evaluation result =
        evaluate(backend(), *loss_of(R"({"class_loss": {"type": "mal"}})"), {0.6, 0.9});

    const double target = std::pow(0.6, 1.5);
    double sum = cross_entropy(K_LOGITS[0], target);
    std::vector<double> gradient = {sigmoid(K_LOGITS[0]) - target};
    for (std::size_t at = 1; at < K_LOGITS.size(); ++at)
    {
        const double weight = std::pow(sigmoid(K_LOGITS[at]), 1.5);
        sum += weight * softplus(K_LOGITS[at]);
        gradient.push_back(weight * sigmoid(K_LOGITS[at]));
    }
    EXPECT_NEAR(result.sum, sum, K_TOLERANCE);
    expect_near(result.gradient, gradient);
}

/** @brief Tests that a positive whose box does not overlap keeps the weight of a positive. */
TEST_F(Medium_FreeClassLoss, APositiveOfNoOverlapStaysAPositive)
{
    const Evaluation result =
        evaluate(backend(), *loss_of(R"({"class_loss": {"type": "mal"}})"), {0.0, 0.9});

    ASSERT_EQ(result.gradient.size(), K_LOGITS.size());
    EXPECT_NEAR(result.gradient[0], sigmoid(K_LOGITS[0]) - std::pow(1e-7, 1.5), K_TOLERANCE);
}
