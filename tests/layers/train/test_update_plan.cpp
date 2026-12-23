/**************************************************************************/
/* test_update_plan.cpp                                                   */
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
 * @file test_update_plan.cpp
 * @brief Tests what UpdatePlan refuses before an update is applied.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <optional>
#include <gtest/gtest.h>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/optim/adamw.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/train/update_plan.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Names the one linear layer every case binds. */
    using Linear = NN::Sequential<NN::Linear>;

    /** @brief Holds a bound classifier of four features and two classes. */
    struct BoundClassifier
    {
        /** @brief Traces four rows and binds them; sets @c ready on success. */
        void prepare(SushiAI::ExecutionBackend& backend)
        {
            SA_ASSERT_OK_AND_ASSIGN(
                built, Train::build_classifier(model, 4, 4, 2, DType::Float32,
                                               Graph::FusionOptions{}, nullptr, false));
            SA_ASSERT_OK_AND_ASSIGN(state, NN::ModelState::create(backend.engine(), model));
            pool = std::make_unique<Graph::TensorPool>(backend.engine());
            SA_ASSERT_OK_AND_ASSIGN(slots, Train::bind_parameters(backend, built, *state, *pool));
            ready = true;
        }

        Linear model{NN::Linear{4, 2}};          /**< Holds the layer. */
        Train::TrainingGraph built;              /**< Holds its training graph. */
        std::optional<NN::ModelState> state;     /**< Holds its parameters. */
        std::unique_ptr<Graph::TensorPool> pool; /**< Holds the step's values. */
        std::vector<Optim::ParameterSlot> slots; /**< Pairs parameters and gradients. */
        bool ready = false;                      /**< Holds whether prepare() ended. */
    };

    /** @brief Provides the engine each case compiles its plan on. */
    class Medium_UpdatePlan : public SaTest::EngineTest
    {

    };
} // namespace

/** @brief Tests that an update before any batch is summed is refused and applies nothing. */
TEST_F(Medium_UpdatePlan, AnUpdateWithNoSummedBatchIsRefused)
{
    BoundClassifier classifier;
    classifier.prepare(backend());
    ASSERT_TRUE(classifier.ready);
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::SGD> optimizer,
                            Optim::SGD::make(backend(), classifier.slots));
    SA_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<Train::UpdatePlan> plan,
                            Train::UpdatePlan::make(backend(), classifier.built.graph,
                                                    *classifier.pool, *optimizer));

    SA_EXPECT_FAILURE(plan->run(), StatusCode::InvalidDescription,
                      "No batch has run since the last update");
    EXPECT_EQ(plan->pending(), 0u);
}

/** @brief Tests that an optimizer whose update cannot be replayed is refused. */
TEST_F(Medium_UpdatePlan, AnOptimizerThatIsNotReplayInvariantIsRefused)
{
    BoundClassifier classifier;
    classifier.prepare(backend());
    ASSERT_TRUE(classifier.ready);
    Optim::AdamWOptions separate;
    separate.kernel = Optim::UpdateKernel::Separate;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::AdamW> optimizer,
                            Optim::AdamW::make(backend(), classifier.slots, separate));

    SA_EXPECT_FAILURE(Train::UpdatePlan::make(backend(), classifier.built.graph,
                                              *classifier.pool, *optimizer),
                      StatusCode::InvalidDescription, "Fused");
}
