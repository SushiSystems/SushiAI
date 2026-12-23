/**************************************************************************/
/* test_carried_run_state.cpp                                             */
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
 * @file test_carried_run_state.cpp
 * @brief Tests that a run's state moves into a rebuilt step by name.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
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
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/carried_run_state.hpp>
#include <SushiAI/train/freeze_rules.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_graph.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    using MLP = NN::Sequential<NN::Linear, NN::ReLU, NN::Linear>;

    constexpr std::int64_t K_BATCH = 8;
    constexpr std::int64_t K_FEATURES = 6;
    constexpr std::int64_t K_CLASSES = 4;

    /** @brief Holds a classifier with its state, pool and momentum SGD. */
    struct Trained
    {
        MLP model{NN::Linear{K_FEATURES, 12}, NN::ReLU{}, NN::Linear{12, K_CLASSES}};
        std::optional<Train::TrainingGraph> built;
        std::optional<NN::ModelState> state;
        std::unique_ptr<Graph::TensorPool> pool;
        std::unique_ptr<Optim::SGD> optimizer;
    };

    class Medium_CarriedRunState : public SaTest::EngineTest
    {
        protected:
            /** @brief Traces, binds and initialises @p run, freezing what @p frozen matches. */
            void prepare(Trained& run, const char* frozen, std::uint64_t seed)
            {
                // The first trace declares the parameters a rule names.
                SA_EXPECT_OK(Train::build_classifier(run.model, K_BATCH, K_FEATURES, K_CLASSES));
                if (frozen != nullptr)
                {
                    const std::vector<Train::FreezeRule> rules{{frozen, std::nullopt, 0}};
                    SA_EXPECT_OK(Train::apply_freeze_rules(
                        run.model,
                        SushiRuntime::span<const Train::FreezeRule>(rules.data(), rules.size()),
                        0));
                }
                SA_ASSERT_OK_AND_ASSIGN(
                    Train::TrainingGraph built,
                    Train::build_classifier(run.model, K_BATCH, K_FEATURES, K_CLASSES));
                run.built.emplace(std::move(built));
                SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                                        NN::ModelState::create(*engine, run.model));
                run.state.emplace(std::move(state));
                run.pool = std::make_unique<Graph::TensorPool>(*engine);
                SA_ASSERT_OK_AND_ASSIGN(
                    std::vector<Optim::ParameterSlot> slots,
                    Train::bind_parameters(backend(), *run.built, *run.state, *run.pool));
                NN::InitPolicy policy;
                policy.seed = seed;
                SA_EXPECT_OK(NN::initialize(backend(), *run.state, policy));
                Optim::SGDOptions options;
                options.learning_rate = 0.1;
                options.momentum = 0.9;
                SA_ASSERT_OK_AND_ASSIGN(run.optimizer,
                                        Optim::SGD::make(backend(), std::move(slots), options));
            }

            /** @brief Runs one step of @p run over the first batch of the seeded data. */
            void train_once(Trained& run)
            {
                Data::SyntheticOptions data;
                data.batch_size = K_BATCH;
                data.batches = 1;
                data.features = K_FEATURES;
                data.classes = K_CLASSES;
                SA_ASSERT_OK_AND_ASSIGN(auto dataset,
                                        Data::SyntheticClassification::make(backend(), data));
                const auto objective = SaTest::classifier_objective(*run.built);
                SA_ASSERT_OK_AND_ASSIGN(
                    auto trainer,
                    Train::Trainer::make(backend(), *run.built, *run.pool, objective,
                                         *run.optimizer, Train::TrainerOptions{}));
                Data::Batch batch;
                ASSERT_TRUE(SaTest::status_is_ok(dataset->read(0, batch)));
                SA_EXPECT_OK(trainer->run_step(batch));
                flush();
            }

            /** @brief Carries @p from into @p to over their optimizers. */
            void carry(Trained& from, Trained& to)
            {
                Optim::RunStateKeeper* const source[] = {from.optimizer.get()};
                Optim::RunStateKeeper* const target[] = {to.optimizer.get()};
                SA_ASSERT_OK_AND_ASSIGN(
                    const Train::CarriedRunState carried,
                    Train::CarriedRunState::take(
                        *from.state,
                        SushiRuntime::span<Optim::RunStateKeeper* const>(source, 1)));
                SA_EXPECT_OK(carried.restore(
                    *to.state, SushiRuntime::span<Optim::RunStateKeeper* const>(target, 1)));
                flush();
            }

            /** @brief Returns the bytes of every state entry of @p run, in entry order. */
            std::vector<std::vector<double>> weights_of(Trained& run)
            {
                std::vector<std::vector<double>> weights;
                for (const NN::StateEntry& entry : run.state->entries())
                {
                    weights.push_back(SaTest::read_tensor(
                        *SaTest::require_value(run.state->tensor(entry.name))));
                }
                return weights;
            }

            /** @brief Returns every momentum of @p run by its name, in the optimizer's order. */
            std::vector<std::pair<std::string, std::vector<double>>> momenta_of(Trained& run)
            {
                const Optim::RunState held = SaTest::require_value(run.optimizer->run_state());
                std::vector<std::pair<std::string, std::vector<double>>> momenta;
                for (const Optim::StateTensor& tensor : held.tensors)
                    momenta.emplace_back(tensor.name, SaTest::read_tensor(tensor.tensor));
                return momenta;
            }
    };
}

/** @brief Tests that a rebuilt run takes the weights, the momentum and the step count. */
TEST_F(Medium_CarriedRunState, ARebuiltRunTakesTheWeightsMomentumAndStepCount)
{
    Trained trained;
    Trained rebuilt;
    prepare(trained, nullptr, 11);
    prepare(rebuilt, nullptr, 22);
    train_once(trained);
    ASSERT_NE(weights_of(rebuilt), weights_of(trained));

    carry(trained, rebuilt);

    EXPECT_EQ(weights_of(rebuilt), weights_of(trained));
    EXPECT_EQ(momenta_of(rebuilt), momenta_of(trained));
    EXPECT_EQ(rebuilt.optimizer->step_count(), 1u);
}

/** @brief Tests that a slot the old run did not train keeps the momentum it was made with. */
TEST_F(Medium_CarriedRunState, AThawedSlotStartsFromZeroMomentum)
{
    Trained frozen;
    Trained thawed;
    prepare(frozen, "0.*", 11);
    prepare(thawed, nullptr, 22);
    train_once(frozen);

    carry(frozen, thawed);

    EXPECT_EQ(weights_of(thawed), weights_of(frozen));
    for (const auto& [name, values] : momenta_of(thawed))
    {
        if (name.rfind("0.", 0) == 0)
            EXPECT_EQ(values, std::vector<double>(values.size(), 0.0)) << name;
    }
}
