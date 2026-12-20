/**************************************************************************/
/* test_after_update.cpp                                                  */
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
 * @file test_after_update.cpp
 * @brief Tests the recorder a Trainer records behind its update, with a weight average.
 * @author Mustafa Garip
 * @see tests/layers/train/test_trainer/test_after_update.md
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <tolerance.hpp>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/classifier_objective/classifier_objective.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/optim/weight_ema.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/ema_slots.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/train/training_step.hpp>

using namespace SushiAI;

namespace SaTest = SushiAI::Test;

namespace
{
    using MLP = NN::Sequential<NN::Linear, NN::ReLU, NN::Linear>;

    constexpr int64_t K_BATCH = 8;
    constexpr int64_t K_FEATURES = 6;
    constexpr int64_t K_CLASSES = 4;
    constexpr int64_t K_BATCHES = 4;

    /** @brief The decay of the average of every case; its share is one half. */
    constexpr double K_DECAY = 0.5;

    /** @brief Bounds three float32 updates of weights below 4 against their double twin. */
    constexpr double K_AVERAGE_TOLERANCE = 64.0 * TestSupport::unit_roundoff<float>();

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

    /** @brief Returns the shadow @p average keeps of the tensor called @p name. */
    SushiBLAS::Tensor shadow_of(const Optim::WeightEMA& average, std::string_view name)
    {
        SushiBLAS::Tensor found;
        for (const Optim::StateTensor& shadow : average.averages())
        {
            if (shadow.name == name)
                found = shadow.tensor;
        }
        return found;
    }

    /** @brief Moves each element of @p shadow half of the way towards @p live. */
    void average_towards(std::vector<double>& shadow, const std::vector<double>& live)
    {
        for (std::size_t i = 0; i < shadow.size(); ++i)
            shadow[i] += (1.0 - K_DECAY) * (live[i] - shadow[i]);
    }

    /** @brief Provides a classifier, its SGD, a weight average and a trainer over them. */
    class Medium_TrainerAfterUpdate : public SaTest::EngineTest
    {
        protected:
            /** @brief Builds the classifier, the optimizer, the data and the average. */
            void prepare_parts()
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

                Optim::EMAOptions averaging;
                averaging.decay = K_DECAY;
                averaging.warmup_tau = 0.0;
                SA_ASSERT_OK_AND_ASSIGN(std::vector<Optim::EMASlot> followed,
                                        Train::bind_ema_slots(*state));
                SA_ASSERT_OK_AND_ASSIGN(
                    average, Optim::WeightEMA::make(backend(), std::move(followed), averaging));
            }

            /**
             * @brief Builds the parts and a trainer whose update reads @p accumulation batches
             *        and records the average behind it; sets @c ready on success.
             */
            void prepare(std::size_t accumulation)
            {
                prepare_parts();
                ASSERT_NE(average, nullptr);

                Train::TrainerOptions options;
                options.accumulation_steps = accumulation;
                options.after_update = average.get();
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

            /** @brief Runs batch @p index and moves @p expected towards the first weight. */
            void run_and_average(std::size_t index, std::vector<double>& expected)
            {
                run_batch(index);
                average_towards(expected, SaTest::read_tensor(slots.front().parameter));
            }

            MLP model{NN::Linear{K_FEATURES, 12}, NN::ReLU{}, NN::Linear{12, K_CLASSES}};
            Train::TrainingGraph built;               /**< @brief Holds its training graph. */
            std::optional<NN::ModelState> state;      /**< @brief Holds its parameters. */
            std::unique_ptr<Graph::TensorPool> pool;  /**< @brief Holds the step's values. */
            std::vector<Optim::ParameterSlot> slots;  /**< @brief Pairs parameters and gradients. */
            std::unique_ptr<Optim::SGD> optimizer;    /**< @brief Applies the updates. */
            std::unique_ptr<Data::SyntheticClassification> dataset; /**< @brief Holds the data. */
            std::optional<Train::CrossEntropyObjective> objective;  /**< @brief Feeds a step. */
            std::unique_ptr<Optim::WeightEMA> average; /**< @brief Follows every tensor. */
            std::unique_ptr<Train::Trainer> trainer;  /**< @brief Holds the trainer under test. */
            bool ready = false;                       /**< @brief Holds whether prepare() ended. */
    };
} // namespace

/** @brief Tests that the average follows every step of a trainer that updates in each. */
TEST_F(Medium_TrainerAfterUpdate, TheRecorderFollowsEveryStep)
{
    prepare(1);
    ASSERT_TRUE(ready);

    run_batch(0);
    run_batch(1);
    run_batch(2);

    EXPECT_EQ(average->followed(), 3u);
}

/** @brief Tests that the average of a weight is the recurrence over its value after each step. */
TEST_F(Medium_TrainerAfterUpdate, TheAverageIsTheRecurrenceOverTheWeightsOfEachStep)
{
    prepare(1);
    ASSERT_TRUE(ready);
    std::vector<double> expected = SaTest::read_tensor(slots.front().parameter);

    run_and_average(0, expected);
    run_and_average(1, expected);
    run_and_average(2, expected);

    EXPECT_THAT(SaTest::read_tensor(shadow_of(*average, slots.front().name)),
                ::testing::Pointwise(::testing::DoubleNear(K_AVERAGE_TOLERANCE), expected));
}

/** @brief Tests that a batch of an accumulating trainer is not an update of the average. */
TEST_F(Medium_TrainerAfterUpdate, ABatchOfAnAccumulatingTrainerIsNoUpdate)
{
    prepare(2);
    ASSERT_TRUE(ready);

    run_batch(0);
    run_batch(1);

    EXPECT_EQ(average->followed(), 0u);
}

/** @brief Tests that the update of an accumulating trainer is one update of the average. */
TEST_F(Medium_TrainerAfterUpdate, AnAppliedUpdateIsOneUpdateOfTheRecorder)
{
    prepare(2);
    ASSERT_TRUE(ready);
    run_batch(0);
    run_batch(1);

    SA_EXPECT_OK(trainer->apply_update());

    EXPECT_EQ(average->followed(), 1u);
}

/** @brief Tests that a recorder behind an optimizer stepped after the replay is refused. */
TEST_F(Medium_TrainerAfterUpdate, ARecorderBesideAPerStepOptimizerIsRefused)
{
    prepare_parts();
    ASSERT_NE(average, nullptr);
    Train::TrainerOptions options;
    options.optimizer_placement = Train::OptimizerPlacement::PerStep;
    options.after_update = average.get();

    SA_EXPECT_FAILURE(
        Train::Trainer::make(backend(), built, *pool, *objective, *optimizer, options),
        StatusCode::InvalidDescription, "after_update", "OptimizerPlacement::PerStep");
}
