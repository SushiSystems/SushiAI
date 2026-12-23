/**************************************************************************/
/* test_focal_tversky_objective.cpp                                       */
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
 * @file test_focal_tversky_objective.cpp
 * @brief Tests the focal Tversky loss graph, its gradient and its factory.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/autograd/gradcheck.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/seeded_noise/host_noise.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/vision/training/focal_tversky_objective.hpp>
#include <SushiAI/vision/training/pixel_losses.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
using Graph::GraphBuilder;
using Graph::ValueID;
using Vision::Training::DiceOperands;
using Vision::Training::make_focal_tversky_objective;
using Vision::Training::TverskyWeights;
namespace SaTest = SushiAI::Test;

namespace
{
    constexpr std::int64_t K_ROWS = 4;
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Bounds the difference of the graph and the host, both in double. */
    constexpr double K_TOLERANCE = 16777216.0 * TestSupport::unit_roundoff<double>();

    /** @brief Holds three kept pixels of classes 0, 1, 1 and one ignored pixel. */
    const std::vector<double> K_LABELS = {0.0, 1.0, 1.0, 255.0};
    const std::vector<double> K_KEPT = {1.0, 1.0, 1.0, 0.0};
    const std::vector<double> K_CLASS_PIXELS = {1.0, 2.0, 0.0};
    const std::vector<double> K_CLASS_WEIGHTS = {0.5, 0.5, 0.0};

    /** @brief Returns the seeded logits of the fixture. */
    std::vector<double> make_logits()
    {
        std::vector<double> logits(static_cast<std::size_t>(K_ROWS * K_CLASSES));
        SaTest::HostNoise(20261223).fill(logits);
        return logits;
    }

    /** @brief Returns the host value of the loss at @p logits. */
    double host_loss(const std::vector<double>& logits, const TverskyWeights& weights)
    {
        std::vector<double> hits(K_CLASSES, 0.0);
        std::vector<double> mass(K_CLASSES, 0.0);
        for (std::size_t row = 0; row < static_cast<std::size_t>(K_ROWS); ++row)
        {
            const double* x = logits.data() + row * K_CLASSES;
            const double sum = std::exp(x[0]) + std::exp(x[1]) + std::exp(x[2]);
            for (std::size_t cls = 0; cls < static_cast<std::size_t>(K_CLASSES); ++cls)
            {
                const double p = std::exp(x[cls]) / sum;
                mass[cls] += K_KEPT[row] * p;
                if (K_LABELS[row] == static_cast<double>(cls))
                    hits[cls] += p;
            }
        }

        double loss = 0.0;
        for (std::size_t cls = 0; cls < static_cast<std::size_t>(K_CLASSES); ++cls)
        {
            const double i = hits[cls];
            const double index =
                i / (i + weights.false_positive * (mass[cls] - i) +
                     weights.false_negative * (K_CLASS_PIXELS[cls] - i) +
                     Vision::Training::K_DICE_EPSILON / 2.0);
            loss += K_CLASS_WEIGHTS[cls] * std::pow(1.0 - index, 1.0 / weights.gamma);
        }
        return loss;
    }

    /** @brief Holds a loss over FLOAT64 logits, compiled with its gradient. */
    class LossProbe
    {
        public:
            /** @brief Builds soft Dice when @p dice, else focal Tversky under @p weights. */
            LossProbe(SushiAI::ExecutionBackend& backend, const TverskyWeights& weights,
                      bool dice)
                : pool_(backend.engine())
            {
                const GraphBuilder builder(graph_);
                logits_ = builder.parameter(Shape{K_ROWS, K_CLASSES}, "logits", DType::Float64);
                operands_.labels = builder.input(Shape{K_ROWS}, "labels", DType::Int32);
                operands_.kept = builder.input(Shape{K_ROWS, 1}, "kept", DType::Float64);
                operands_.class_pixels =
                    builder.input(Shape{K_CLASSES}, "class_pixels", DType::Float64);
                operands_.class_weights =
                    builder.input(Shape{K_CLASSES}, "class_weights", DType::Float64);
                total_ = dice ? Vision::Training::emit_soft_dice(builder, graph_, logits_,
                                                                 operands_)
                                    .value()
                              : Vision::Training::emit_focal_tversky(builder, graph_, logits_,
                                                                     operands_, weights)
                                    .value();
                const std::vector<ValueID> wrt = {logits_};
                gradient_ = Autograd::differentiate(
                                graph_, total_,
                                SushiRuntime::span<const ValueID>(wrt.data(), wrt.size()))
                                .value()[0];

                SA_EXPECT_OK(pool_.materialise_leaves(graph_));
                Result<std::unique_ptr<Graph::CompiledStep>> compiled =
                    Graph::CompiledStep::compile(backend, graph_, pool_);
                SA_EXPECT_OK(compiled);
                if (!compiled.has_value())
                    return;

                step_ = std::move(compiled).value();
                SaTest::write_tensor(pool_.tensor(operands_.labels), K_LABELS);
                SaTest::write_tensor(pool_.tensor(operands_.kept), K_KEPT);
                SaTest::write_tensor(pool_.tensor(operands_.class_pixels), K_CLASS_PIXELS);
                SaTest::write_tensor(pool_.tensor(operands_.class_weights), K_CLASS_WEIGHTS);
            }

            /** @brief Returns whether the step compiled. */
            bool ready() const { return step_ != nullptr; }

            /** @brief Returns the loss at @p logits. */
            double value(SushiRuntime::span<const double> logits)
            {
                run_at(logits);
                return SaTest::read_tensor(pool_.tensor(total_))[0];
            }

            /** @brief Writes the gradient at @p logits into @p out. */
            void gradient(SushiRuntime::span<const double> logits, SushiRuntime::span<double> out)
            {
                run_at(logits);
                const std::vector<double> values = SaTest::read_tensor(pool_.tensor(gradient_));
                for (std::size_t at = 0; at < out.size(); ++at)
                    out[at] = values[at];
            }

        private:
            /** @brief Writes @p logits and runs the step. */
            void run_at(SushiRuntime::span<const double> logits)
            {
                SaTest::write_tensor(pool_.tensor(logits_), logits);
                SA_EXPECT_OK(step_->run());
            }

            Graph::Graph graph_;                        /**< @brief Holds the loss graph. */
            Graph::TensorPool pool_;                    /**< @brief Holds its tensors. */
            std::unique_ptr<Graph::CompiledStep> step_; /**< @brief Holds the step. */
            ValueID logits_ = Graph::K_NO_VALUE;        /**< @brief Holds the parameter. */
            ValueID total_ = Graph::K_NO_VALUE;         /**< @brief Holds the loss. */
            ValueID gradient_ = Graph::K_NO_VALUE;      /**< @brief Holds its gradient. */
            DiceOperands operands_;                     /**< @brief Holds the leaves. */
    };

    /** @brief Returns the context of a [2, 4, 4, 3] segmentation model. */
    Train::ObjectiveContext make_context()
    {
        Train::ObjectiveContext given;
        given.batch = 2;
        given.input_sample = Shape{4, 4, 3};
        given.outputs.push_back(Train::OutputShape{"output", Shape{2, 4, 4, 3}});
        return given;
    }

    /** @brief Returns the section @p text states. */
    Config::Value section_from(const char* text)
    {
        return Config::parse_json(text, "<test>").value();
    }

    class Medium_FocalTversky : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that half weights and a gamma of 1 give soft Dice. */
TEST_F(Medium_FocalTversky, AtHalfWeightsAndGammaOneItEqualsSoftDice)
{
    const std::vector<double> logits = make_logits();
    LossProbe dice(backend(), {}, true);
    LossProbe tversky(backend(), TverskyWeights{0.5, 0.5, 1.0}, false);
    ASSERT_TRUE(dice.ready());
    ASSERT_TRUE(tversky.ready());

    EXPECT_NEAR(tversky.value(logits), dice.value(logits), K_TOLERANCE);
}

/** @brief Tests that the default weights give the host evaluation. */
TEST_F(Medium_FocalTversky, AtTheDefaultsItEqualsTheHostEvaluation)
{
    const std::vector<double> logits = make_logits();
    LossProbe probe(backend(), TverskyWeights{}, false);
    ASSERT_TRUE(probe.ready());

    EXPECT_NEAR(probe.value(logits), host_loss(logits, TverskyWeights{}), K_TOLERANCE);
}

/** @brief Tests that the gradient agrees with central differences. */
TEST_F(Medium_FocalTversky, ItsGradientPassesTheJacobianCheck)
{
    std::vector<double> logits = make_logits();
    LossProbe probe(backend(), TverskyWeights{}, false);
    ASSERT_TRUE(probe.ready());

    const Autograd::GradCheckResult result = Autograd::check_full_jacobian(
        [&probe](SushiRuntime::span<const double> at) { return probe.value(at); },
        [&probe](SushiRuntime::span<const double> at, SushiRuntime::span<double> out)
        { probe.gradient(at, out); },
        logits);

    EXPECT_TRUE(result.passed) << result.to_string();
}

/** @brief Tests that the factory reads the weights and names the objective. */
TEST(Small_FocalTverskyFactory, ReadsTheWeightsOfTheSection)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::Objective> objective,
        make_focal_tversky_objective(
            make_context(),
            section_from(R"({"false_positive_weight": 0.2, "false_negative_weight": 0.8,
                             "gamma": 2.0, "ignore_index": 255})"),
            "the objective block"));

    EXPECT_EQ(objective->name(), "focal_tversky");
    const auto* const made =
        dynamic_cast<const Vision::Training::FocalTverskyObjective*>(objective.get());
    ASSERT_NE(made, nullptr);
    EXPECT_EQ(made->weights().false_positive, 0.2);
    EXPECT_EQ(made->weights().false_negative, 0.8);
    EXPECT_EQ(made->weights().gamma, 2.0);
}

/** @brief Tests that unusable weights and unknown keys are refused. */
TEST(Small_FocalTverskyFactory, RefusesUnusableWeightsAndUnknownKeys)
{
    SA_EXPECT_FAILURE(
        make_focal_tversky_objective(
            make_context(),
            section_from(R"({"false_positive_weight": 0, "false_negative_weight": 0})"),
            "the objective block"),
        StatusCode::InvalidDescription, "not both 0");
    SA_EXPECT_FAILURE(make_focal_tversky_objective(make_context(),
                                                   section_from(R"({"gamma": 0})"),
                                                   "the objective block"),
                      StatusCode::InvalidDescription, "gamma");
    SA_EXPECT_FAILURE(make_focal_tversky_objective(make_context(),
                                                   section_from(R"({"alpha": 0.5})"),
                                                   "the objective block"),
                      StatusCode::InvalidDescription, "'alpha'", "'false_positive_weight'");
}
