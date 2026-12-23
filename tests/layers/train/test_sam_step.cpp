/**************************************************************************/
/* test_sam_step.cpp                                                      */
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
 * @file test_sam_step.cpp
 * @brief Tests SamStep: an update from the gradient at the perturbed weights.
 * @author Mustafa Garip
 * @see tests/layers/train/test_sam_step.md
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/seeded_noise/host_noise.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/batch_step_factory.hpp>
#include <SushiAI/train/sam_step.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/train/training_step.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using Optim::SharpnessOptions;
using Train::SamStep;
using Train::TrainingStep;
using Train::TrainingStepOptions;

namespace
{
    /** @brief Names the classifier every case compiles. */
    using MLP = NN::Sequential<NN::Linear, NN::ReLU, NN::Linear>;

    /** @brief Input features of the classifier. */
    constexpr std::int64_t K_FEATURES = 6;

    /** @brief Hidden units of the classifier. */
    constexpr std::int64_t K_HIDDEN = 8;

    /** @brief Classes the classifier ends in. */
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Rows of the batch. */
    constexpr std::int64_t K_ROWS = 8;

    /** @brief The rate of the plain SGD every case steps with. */
    constexpr double K_RATE = 0.1;

    /** @brief Seeds the inputs of the batch. */
    constexpr std::uint64_t K_INPUT_SEED = 0x53414D'0001ull;

    /** @brief Seeds the starting parameters; slot i reads the stream of this seed plus i. */
    constexpr std::uint64_t K_PARAMETER_SEED = 0x53414D'1000ull;

    /** @brief Bounds the float32 error of one step on values of order one. */
    constexpr double K_TOLERANCE = 256.0 * TestSupport::unit_roundoff<float>();

    /** @brief Holds a classifier with its bound graph, batch and plain SGD. */
    struct Classifier
    {
        /** @brief Traces, binds, writes the starting weights and the batch. */
        void prepare(ExecutionBackend& backend)
        {
            SA_ASSERT_OK_AND_ASSIGN(
                built, Train::build_classifier(model, K_ROWS, K_FEATURES, K_CLASSES,
                                               DType::Float32, Graph::FusionOptions{}, nullptr,
                                               false));
            SA_ASSERT_OK_AND_ASSIGN(state, NN::ModelState::create(backend.engine(), model));
            pool = std::make_unique<Graph::TensorPool>(backend.engine());
            SA_ASSERT_OK_AND_ASSIGN(slots, Train::bind_parameters(backend, built, *state, *pool));
            write_weights(starting_weights());
            write_batch();

            Optim::SGDOptions options;
            options.learning_rate = K_RATE;
            options.momentum = 0.0;
            options.weight_decay = 0.0;
            SA_ASSERT_OK_AND_ASSIGN(optimizer, Optim::SGD::make(backend, slots, options));
            ready = true;
        }

        /** @brief Returns seeded weights, one vector a slot. */
        std::vector<std::vector<double>> starting_weights() const
        {
            std::vector<std::vector<double>> weights;
            for (std::size_t i = 0; i < slots.size(); ++i)
            {
                SaTest::HostNoise noise(K_PARAMETER_SEED + i);
                std::vector<double> values(
                    static_cast<std::size_t>(slots[i].parameter.num_elements));
                noise.fill(values, 0.5);
                weights.push_back(std::move(values));
            }
            return weights;
        }

        /** @brief Writes @p weights into the parameters. */
        void write_weights(const std::vector<std::vector<double>>& weights)
        {
            for (std::size_t i = 0; i < slots.size(); ++i)
                SaTest::write_tensor(slots[i].parameter, weights[i]);
        }

        /** @brief Writes the seeded inputs and one-hot targets of the batch. */
        void write_batch()
        {
            SaTest::HostNoise noise(K_INPUT_SEED);
            std::vector<double> inputs(static_cast<std::size_t>(K_ROWS * K_FEATURES));
            noise.fill(inputs, 1.0);
            std::vector<double> targets(static_cast<std::size_t>(K_ROWS * K_CLASSES), 0.0);
            for (std::int64_t row = 0; row < K_ROWS; ++row)
                targets[static_cast<std::size_t>(row * K_CLASSES + row % K_CLASSES)] = 1.0;
            SaTest::write_tensor(pool->tensor(built.spec.inputs), inputs);
            SaTest::write_tensor(pool->tensor(built.spec.targets), targets);
        }

        /** @brief Returns every parameter, slot after slot. */
        std::vector<double> parameters() const
        {
            std::vector<double> values;
            for (const Optim::ParameterSlot& slot : slots)
            {
                const std::vector<double> read = SaTest::read_tensor(slot.parameter);
                values.insert(values.end(), read.begin(), read.end());
            }
            return values;
        }

        MLP model{NN::Linear{K_FEATURES, K_HIDDEN}, NN::ReLU{},
                  NN::Linear{K_HIDDEN, K_CLASSES}}; /**< @brief Holds the classifier. */
        Train::TrainingGraph built;                 /**< @brief Holds its training graph. */
        std::optional<NN::ModelState> state;        /**< @brief Holds its parameters. */
        std::unique_ptr<Graph::TensorPool> pool;    /**< @brief Holds the step's values. */
        std::vector<Optim::ParameterSlot> slots;    /**< @brief Pairs parameters and gradients. */
        std::unique_ptr<Optim::SGD> optimizer;      /**< @brief Steps plain SGD. */
        bool ready = false;                         /**< @brief Holds whether prepare() ended. */
    };

    /**
     * @brief Returns the parameters one SAM step leaves, from the gradients two forward and
     *        backward passes of @p probe give, the perturbation and the update in double.
     */
    std::vector<double> reference_step(ExecutionBackend& backend, Classifier& probe,
                                       const SharpnessOptions& sharpness)
    {
        TrainingStepOptions options;
        options.optimizer_placement = Train::OptimizerPlacement::Deferred;
        const std::unique_ptr<TrainingStep> gradients = SaTest::require_value(TrainingStep::make(
            backend, probe.built.graph, *probe.pool, *probe.optimizer, {}, options));
        std::vector<std::vector<double>> theta;
        for (const Optim::ParameterSlot& slot : probe.slots)
            theta.push_back(SaTest::read_tensor(slot.parameter));

        SA_EXPECT_OK(gradients->run());
        std::vector<std::vector<double>> first;
        double squares = 0.0;
        for (std::size_t i = 0; i < probe.slots.size(); ++i)
        {
            first.push_back(SaTest::read_tensor(probe.slots[i].gradient));
            for (std::size_t e = 0; e < first[i].size(); ++e)
            {
                const double weight = sharpness.adaptive ? std::abs(theta[i][e]) : 1.0;
                squares += weight * weight * first[i][e] * first[i][e];
            }
        }

        const double scale = sharpness.rho / (std::sqrt(squares) + sharpness.epsilon);
        std::vector<std::vector<double>> perturbed = theta;
        for (std::size_t i = 0; i < perturbed.size(); ++i)
        {
            for (std::size_t e = 0; e < perturbed[i].size(); ++e)
            {
                const double weight = sharpness.adaptive ? theta[i][e] * theta[i][e] : 1.0;
                perturbed[i][e] += scale * weight * first[i][e];
            }
        }
        probe.write_weights(perturbed);
        SA_EXPECT_OK(gradients->run());

        std::vector<double> updated;
        for (std::size_t i = 0; i < probe.slots.size(); ++i)
        {
            const std::vector<double> second = SaTest::read_tensor(probe.slots[i].gradient);
            for (std::size_t e = 0; e < second.size(); ++e)
                updated.push_back(theta[i][e] - K_RATE * second[e]);
        }
        probe.write_weights(theta);
        return updated;
    }

    /** @brief Returns a SamStep over @p classifier. */
    std::unique_ptr<SamStep> make_sam(ExecutionBackend& backend, Classifier& classifier,
                                      const SharpnessOptions& sharpness)
    {
        return SaTest::require_value(SamStep::make(backend, classifier.built.graph,
                                                   *classifier.pool, *classifier.optimizer, {},
                                                   {}, sharpness));
    }

    /** @brief Returns a matcher for parameters within K_TOLERANCE of @p expected. */
    auto matches(const std::vector<double>& expected)
    {
        return ::testing::Pointwise(::testing::DoubleNear(K_TOLERANCE), expected);
    }

    /** @brief Provides the engine each case compiles its steps on. */
    class Medium_SamStep : public SaTest::EngineTest
    {

    };
} // namespace

/** @brief Tests that a run updates the weights with the gradient at theta plus epsilon. */
TEST_F(Medium_SamStep, ARunUpdatesFromTheGradientAtThePerturbedWeights)
{
    SharpnessOptions sharpness;
    sharpness.rho = 0.5;
    Classifier probe;
    probe.prepare(backend());
    ASSERT_TRUE(probe.ready);
    const std::vector<double> expected = reference_step(backend(), probe, sharpness);
    Classifier trained;
    trained.prepare(backend());
    ASSERT_TRUE(trained.ready);
    const std::unique_ptr<SamStep> step = make_sam(backend(), trained, sharpness);

    SA_EXPECT_OK(step->run());

    EXPECT_THAT(trained.parameters(), matches(expected));
}

/** @brief Tests that an adaptive run scales its perturbation by the weight magnitudes. */
TEST_F(Medium_SamStep, AnAdaptiveRunPerturbsByTheWeightMagnitudes)
{
    SharpnessOptions sharpness;
    sharpness.rho = 2.0;
    sharpness.adaptive = true;
    Classifier probe;
    probe.prepare(backend());
    ASSERT_TRUE(probe.ready);
    const std::vector<double> expected = reference_step(backend(), probe, sharpness);
    Classifier trained;
    trained.prepare(backend());
    ASSERT_TRUE(trained.ready);
    const std::unique_ptr<SamStep> step = make_sam(backend(), trained, sharpness);

    SA_EXPECT_OK(step->run());

    EXPECT_THAT(trained.parameters(), matches(expected));
}

/** @brief Tests that repeated runs replay each plan without compiling it again. */
TEST_F(Medium_SamStep, RepeatedRunsCompileEachPlanOnce)
{
    Classifier trained;
    trained.prepare(backend());
    ASSERT_TRUE(trained.ready);
    const std::unique_ptr<SamStep> step = make_sam(backend(), trained, SharpnessOptions{});

    SA_EXPECT_OK(step->run());
    SA_EXPECT_OK(step->run());
    SA_EXPECT_OK(step->run());

    EXPECT_EQ(step->ascent_step().compile_count(), 1u);
    EXPECT_EQ(step->step().compile_count(), 1u);
}

/** @brief Tests that the factory refuses SAM beside several batches per update. */
TEST_F(Medium_SamStep, SeveralBatchesPerUpdateAreRefused)
{
    Classifier trained;
    trained.prepare(backend());
    ASSERT_TRUE(trained.ready);
    Train::BatchStepOptions options;
    options.batches_per_update = 2;
    options.sharpness = SharpnessOptions{};

    SA_EXPECT_FAILURE(Train::make_batch_step(backend(), trained.built.graph, *trained.pool,
                                             *trained.optimizer, {}, options),
                      StatusCode::InvalidDescription, "batches per update");
}

/** @brief Tests that a placement other than InPlan is refused. */
TEST_F(Medium_SamStep, APerStepPlacementIsRefused)
{
    Classifier trained;
    trained.prepare(backend());
    ASSERT_TRUE(trained.ready);
    TrainingStepOptions options;
    options.optimizer_placement = Train::OptimizerPlacement::PerStep;

    SA_EXPECT_FAILURE(SamStep::make(backend(), trained.built.graph, *trained.pool,
                                    *trained.optimizer, {}, options, SharpnessOptions{}),
                      StatusCode::InvalidDescription, "InPlan");
}
