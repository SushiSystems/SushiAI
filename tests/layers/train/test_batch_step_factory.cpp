/**************************************************************************/
/* test_batch_step_factory.cpp                                            */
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
 * @file test_batch_step_factory.cpp
 * @brief Tests make_batch_step: the step it builds for a count of batches and what it refuses.
 * @author Mustafa Garip
 * @see tests/layers/train/test_batch_step_factory.md
 */

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/batch_step_factory.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_graph.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds a one-layer classifier over zeros, its step values and its SGD. */
    struct Classifier
    {
        /** @brief Traces, binds, writes zeros and builds the optimizer; sets @c ready. */
        void prepare(ExecutionBackend& backend)
        {
            SA_ASSERT_OK_AND_ASSIGN(built, Train::build_classifier(model, 2, 4, 3));
            SA_ASSERT_OK_AND_ASSIGN(state, NN::ModelState::create(backend.engine(), model));
            pool = std::make_unique<Graph::TensorPool>(backend.engine());
            SA_ASSERT_OK_AND_ASSIGN(const std::vector<Optim::ParameterSlot> slots,
                                    Train::bind_parameters(backend, built, *state, *pool));
            for (const Optim::ParameterSlot& slot : slots)
                zero(slot.parameter);
            zero(pool->tensor(built.spec.inputs));
            zero(pool->tensor(built.spec.targets));
            SA_ASSERT_OK_AND_ASSIGN(optimizer,
                                    Optim::SGD::make(backend, slots, Optim::SGDOptions{}));
            ready = true;
        }

        /** @brief Writes zeros into every element of @p tensor. */
        static void zero(const SushiBLAS::Tensor& tensor)
        {
            SaTest::write_tensor(
                tensor, std::vector<double>(static_cast<std::size_t>(tensor.num_elements), 0.0));
        }

        /** @brief Returns the step of @p options over this classifier. */
        Result<std::unique_ptr<Train::StagedBatchStep>> step_of(ExecutionBackend& backend,
                                                                Train::BatchStepOptions options)
        {
            return Train::make_batch_step(backend, built.graph, *pool, *optimizer, {},
                                          std::move(options));
        }

        NN::Sequential<NN::Linear> model{NN::Linear{4, 3}}; /**< Holds the classifier. */
        Train::TrainingGraph built;                        /**< Holds its training graph. */
        std::optional<NN::ModelState> state;               /**< Holds its parameters. */
        std::unique_ptr<Graph::TensorPool> pool;           /**< Holds the step's values. */
        std::unique_ptr<Optim::SGD> optimizer;             /**< Updates the parameters. */
        bool ready = false;                                /**< Says prepare() ended. */
    };

    /** @brief Provides the engine each case compiles its step on. */
    class Medium_BatchStepFactory : public SaTest::EngineTest
    {

    };
} // namespace

/** @brief Tests that the step of one batch per update updates in its run. */
TEST_F(Medium_BatchStepFactory, TheStepOfOneBatchPerUpdateUpdatesInItsRun)
{
    Classifier classifier;
    classifier.prepare(backend());
    ASSERT_TRUE(classifier.ready);
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::BatchStep> step,
                            classifier.step_of(backend(), {}));

    SA_EXPECT_OK(step->run());

    EXPECT_EQ(classifier.optimizer->step_count(), 1u);
    EXPECT_EQ(step->pending(), 0u);
}

/** @brief Tests that the step of two batches per update waits for its update. */
TEST_F(Medium_BatchStepFactory, TheStepOfTwoBatchesPerUpdateWaitsForItsUpdate)
{
    Classifier classifier;
    classifier.prepare(backend());
    ASSERT_TRUE(classifier.ready);
    Train::BatchStepOptions options;
    options.batches_per_update = 2;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::BatchStep> step,
                            classifier.step_of(backend(), options));

    SA_EXPECT_OK(step->run());

    EXPECT_EQ(classifier.optimizer->step_count(), 0u);
    EXPECT_EQ(step->pending(), 1u);
}

/** @brief Tests that an update of no batch is refused. */
TEST_F(Medium_BatchStepFactory, NoBatchPerUpdateIsRefused)
{
    Classifier classifier;
    classifier.prepare(backend());
    ASSERT_TRUE(classifier.ready);
    Train::BatchStepOptions options;
    options.batches_per_update = 0;

    SA_EXPECT_FAILURE(classifier.step_of(backend(), options), StatusCode::InvalidDescription,
                      "at least one batch");
}

/** @brief Tests that several batches per update take no placement other than InPlan. */
TEST_F(Medium_BatchStepFactory, SeveralBatchesBesideAnotherPlacementAreRefused)
{
    Classifier classifier;
    classifier.prepare(backend());
    ASSERT_TRUE(classifier.ready);
    Train::BatchStepOptions options;
    options.batches_per_update = 2;
    options.step.optimizer_placement = Train::OptimizerPlacement::PerStep;

    SA_EXPECT_FAILURE(classifier.step_of(backend(), options), StatusCode::InvalidDescription,
                      "OptimizerPlacement::InPlan");
}

/** @brief Tests that a step of SAM shares no update and every other step does. */
TEST(Small_BatchStepFactory, OnlyAStepWithoutSharpnessCanShareAnUpdate)
{
    Train::BatchStepOptions options;
    EXPECT_TRUE(Train::can_share_update(options));

    options.sharpness = Optim::SharpnessOptions{};
    EXPECT_FALSE(Train::can_share_update(options));
}

