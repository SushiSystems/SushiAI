/**************************************************************************/
/* test_batch_feed.cpp                                                    */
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
 * @file test_batch_feed.cpp
 * @brief Tests that a batch reaches the leaves of a training graph.
 * @author Mustafa Garip
 */

#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/classifier_objective/classifier_objective.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/batch_feed.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/training_graph.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    using MLP = NN::Sequential<NN::Linear, NN::ReLU, NN::Linear>;

    /** @brief Builds a classifier graph of four samples of six features and a pool for it. */
    class Medium_BatchFeed : public SaTest::EngineTest
    {
        protected:
            /** @brief Traces the graph and materialises its leaves. */
            void SetUp() override
            {
                SaTest::EngineTest::SetUp();
                SA_ASSERT_OK_AND_ASSIGN(built, Train::build_classifier(model, 4, 6, 3));
                pool = std::make_unique<Graph::TensorPool>(*engine);
                SA_EXPECT_OK(pool->materialise_leaves(built.graph));
                objective.emplace(SaTest::classifier_objective(built));
            }

            /** @brief Returns the first batch of @p features values per sample. */
            Data::Batch batch_of(int64_t features)
            {
                Data::SyntheticOptions options;
                options.batch_size = 4;
                options.batches = 1;
                options.features = features;
                options.classes = 3;
                const std::unique_ptr<Data::SyntheticClassification> data =
                    SaTest::require_value(
                        Data::SyntheticClassification::make(backend(), options));
                Data::Batch batch;
                SA_EXPECT_OK(data->read(0, batch));
                return batch;
            }

            /** @brief Feeds @p batch into the graph's leaves. */
            Status feed(const Data::Batch& batch)
            {
                const Train::FedLeaves leaves{built.spec.inputs, built.leaves,
                                              built.extra_inputs.leaves()};
                return Train::feed_batch(backend(), batch, *objective, leaves, *pool, feeds);
            }

            MLP model{NN::Linear{6, 8}, NN::ReLU{}, NN::Linear{8, 3}};
            Train::TrainingGraph built;               /**< @brief Holds the graph. */
            std::unique_ptr<Graph::TensorPool> pool;  /**< @brief Holds its leaves. */
            std::optional<Train::CrossEntropyObjective> objective; /**< @brief Feeds. */
            std::vector<Train::NamedFeed> feeds;      /**< @brief Scratch of the feed. */
    };
} // namespace

/** @brief Tests that the input leaf holds the batch's inputs and each target row one class. */
TEST_F(Medium_BatchFeed, WritesTheInputsAndTheTargets)
{
    const Data::Batch batch = batch_of(6);

    SA_EXPECT_OK(feed(batch));

    EXPECT_EQ(SaTest::read_tensor(pool->tensor(built.spec.inputs)),
              SaTest::read_tensor(batch.inputs));
    const std::vector<double> targets = SaTest::read_tensor(pool->tensor(built.spec.targets));
    for (std::size_t row = 0; row < 4; ++row)
        EXPECT_EQ(targets[row * 3] + targets[row * 3 + 1] + targets[row * 3 + 2], 1.0) << row;
}

/** @brief Tests that inputs of another shape are refused. */
TEST_F(Medium_BatchFeed, RefusesInputsOfAnotherShape)
{
    SA_EXPECT_FAILURE(feed(batch_of(5)), StatusCode::Incompatible, "inputs");
}
