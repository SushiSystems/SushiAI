/**************************************************************************/
/* test_accumulation.cpp                                                  */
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
 * @file test_accumulation.cpp
 * @brief Tests the Trainer whose update reads several batches: run_step, apply_update and fit.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/classifier_objective/classifier_objective.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_graph.hpp>

using namespace SushiAI;

// SaTest keeps SushiAI::Test reachable inside TEST_F; see tests/layers/train/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    using MLP = NN::Sequential<NN::Linear, NN::ReLU, NN::Linear>;

    constexpr int64_t K_BATCH = 8;
    constexpr int64_t K_FEATURES = 6;
    constexpr int64_t K_CLASSES = 4;

    /** @brief The batches of an epoch: two full updates of two batches and one left over. */
    constexpr int64_t K_BATCHES = 5;

    /** @brief Returns the options of the data every case reads. */
    Data::SyntheticOptions data_options()
    {
        Data::SyntheticOptions options;
        options.batch_size = K_BATCH;
        options.batches = K_BATCHES;
        options.features = K_FEATURES;
        options.classes = K_CLASSES;
        return options;
    }

    /** @brief Provides the engine, a classifier, its SGD and a trainer over them. */
    class Medium_TrainerAccumulation : public SaTest::EngineTest
    {
        protected:
            /**
             * @brief Builds the classifier, the optimizer, the data and a trainer whose update
             *        reads @p accumulation batches; sets @c ready on success.
             */
            void prepare(std::size_t accumulation, int64_t epochs = 1)
            {
                SA_ASSERT_OK_AND_ASSIGN(
                    built, Train::build_classifier(model, K_BATCH, K_FEATURES, K_CLASSES));
                SA_ASSERT_OK_AND_ASSIGN(state, NN::ModelState::create(*engine, model));
                pool = std::make_unique<Graph::TensorPool>(*engine);
                SA_ASSERT_OK_AND_ASSIGN(slots,
                                        Train::bind_parameters(backend(), built, *state, *pool));
                SA_EXPECT_OK(NN::initialize(backend(), *state));
                Optim::SGDOptions sgd;
                sgd.learning_rate = 0.1;
                SA_ASSERT_OK_AND_ASSIGN(optimizer, Optim::SGD::make(backend(), slots, sgd));
                SA_ASSERT_OK_AND_ASSIGN(
                    dataset, Data::SyntheticClassification::make(backend(), data_options()));
                objective.emplace(SaTest::classifier_objective(built));

                Train::TrainerOptions options;
                options.epochs = epochs;
                options.accumulation_steps = accumulation;
                SA_ASSERT_OK_AND_ASSIGN(trainer,
                                        Train::Trainer::make(backend(), built, *pool, *objective,
                                                             *optimizer, options));
                ready = true;
            }

            /** @brief Runs the step of batch @p index of the data. */
            void run_batch(std::size_t index)
            {
                Data::Batch batch;
                SA_EXPECT_OK(dataset->read(index, batch));
                SA_EXPECT_OK(trainer->run_step(batch));
            }

            MLP model{NN::Linear{K_FEATURES, 12}, NN::ReLU{}, NN::Linear{12, K_CLASSES}};
            Train::TrainingGraph built;               /**< @brief Holds its training graph. */
            std::optional<NN::ModelState> state;      /**< @brief Holds its parameters. */
            std::unique_ptr<Graph::TensorPool> pool;  /**< @brief Holds the step's values. */
            std::vector<Optim::ParameterSlot> slots;  /**< @brief Pairs parameters and gradients. */
            std::unique_ptr<Optim::SGD> optimizer;    /**< @brief Applies the updates. */
            std::unique_ptr<Data::SyntheticClassification> dataset; /**< @brief Holds the data. */
            std::optional<Train::CrossEntropyObjective> objective;  /**< @brief Feeds a step. */
            std::unique_ptr<Train::Trainer> trainer;  /**< @brief Holds the trainer under test. */
            bool ready = false;                       /**< @brief Holds whether prepare() ended. */
    };
} // namespace

/** @brief Tests that a step of an accumulating trainer leaves the update pending. */
TEST_F(Medium_TrainerAccumulation, AStepLeavesItsUpdatePending)
{
    prepare(2);
    ASSERT_TRUE(ready);

    run_batch(0);

    EXPECT_EQ(trainer->pending_batches(), 1u);
    EXPECT_EQ(optimizer->step_count(), 0u);
}

/** @brief Tests that apply_update takes one step of the optimizer over the pending batches. */
TEST_F(Medium_TrainerAccumulation, ApplyUpdateTakesOneStepOverThePendingBatches)
{
    prepare(2);
    ASSERT_TRUE(ready);
    run_batch(0);
    run_batch(1);

    SA_EXPECT_OK(trainer->apply_update());

    EXPECT_EQ(trainer->pending_batches(), 0u);
    EXPECT_EQ(optimizer->step_count(), 1u);
}

/** @brief Tests that fit updates after every two batches and once more for the fifth. */
TEST_F(Medium_TrainerAccumulation, FitUpdatesAfterItsBatchesAndAtTheEndOfAnEpoch)
{
    prepare(2, 2);
    ASSERT_TRUE(ready);

    SA_ASSERT_OK_AND_ASSIGN(const Train::RunReport report, trainer->fit(*dataset));

    EXPECT_EQ(report.steps, static_cast<std::size_t>(2 * K_BATCHES));
    EXPECT_EQ(optimizer->step_count(), 6u);
    EXPECT_EQ(trainer->pending_batches(), 0u);
}

/** @brief Tests that the plan of the graph compiles once over a fit that accumulates. */
TEST_F(Medium_TrainerAccumulation, AFitThatAccumulatesCompilesOnce)
{
    prepare(2, 2);
    ASSERT_TRUE(ready);

    SA_ASSERT_OK_AND_ASSIGN(const Train::RunReport report, trainer->fit(*dataset));

    EXPECT_EQ(report.compile_count, 1u);
    EXPECT_FALSE(trainer->optimizer_is_in_plan());
}

/** @brief Tests that a trainer whose every step updates refuses an update of its own. */
TEST_F(Medium_TrainerAccumulation, ATrainerThatUpdatesInEveryStepRefusesApplyUpdate)
{
    prepare(1);
    ASSERT_TRUE(ready);

    SA_EXPECT_FAILURE(trainer->apply_update(), StatusCode::InvalidDescription,
                      "accumulation_steps");
    EXPECT_EQ(trainer->pending_batches(), 0u);
}

/** @brief Tests that an accumulation of no batch is refused. */
TEST_F(Medium_TrainerAccumulation, AnAccumulationOfNoBatchIsRefused)
{
    prepare(1);
    ASSERT_TRUE(ready);
    Train::TrainerOptions options;
    options.accumulation_steps = 0;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::SGD> other,
                            Optim::SGD::make(backend(), slots, Optim::SGDOptions{}));

    SA_EXPECT_FAILURE(Train::Trainer::make(backend(), built, *pool, *objective, *other, options),
                      StatusCode::InvalidDescription, "accumulation_steps",
                      "at least one batch");
}

/** @brief Tests that several batches per update are refused beside a per-step optimizer. */
TEST_F(Medium_TrainerAccumulation, AnAccumulationBesideAPerStepOptimizerIsRefused)
{
    prepare(1);
    ASSERT_TRUE(ready);
    Train::TrainerOptions options;
    options.accumulation_steps = 2;
    options.optimizer_placement = Train::OptimizerPlacement::PerStep;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::SGD> other,
                            Optim::SGD::make(backend(), slots, Optim::SGDOptions{}));

    SA_EXPECT_FAILURE(Train::Trainer::make(backend(), built, *pool, *objective, *other, options),
                      StatusCode::InvalidDescription, "accumulation_steps of 2",
                      "OptimizerPlacement::InPlan");
}
