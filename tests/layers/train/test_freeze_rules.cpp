/**************************************************************************/
/* test_freeze_rules.cpp                                                  */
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
 * @file test_freeze_rules.cpp
 * @brief Tests the "freeze" rules of a training file and a step over frozen parameters.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/classifier_objective/classifier_objective.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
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

    /** @brief Parses @p text as the "freeze" value of a training file. */
    Config::Value freeze_section(std::string_view text)
    {
        return SaTest::require_value(Config::parse_json(text, "<test>"));
    }

    /** @brief Views @p rules as the span the queries take. */
    SushiRuntime::span<const Train::FreezeRule> span_of(const std::vector<Train::FreezeRule>& rules)
    {
        return SushiRuntime::span<const Train::FreezeRule>(rules.data(), rules.size());
    }

    class Medium_FrozenParameters : public SaTest::EngineTest
    {
    };
}

/** @brief Tests that a string entry freezes each name its wildcard matches, in every epoch. */
TEST(Small_FreezeRules, AStringEntryFreezesEveryNameItMatchesInEveryEpoch)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::vector<Train::FreezeRule> rules,
        Train::read_freeze_rules(freeze_section(R"(["backbone.*"])"), "the freeze block"));

    EXPECT_TRUE(Train::is_frozen_at(span_of(rules), "backbone.0.weight", 0));
    EXPECT_TRUE(Train::is_frozen_at(span_of(rules), "backbone.0.weight", 1000));
    EXPECT_FALSE(Train::is_frozen_at(span_of(rules), "head.weight", 0));
}

/** @brief Tests that a rule with "until_epoch" holds its parameters frozen before that epoch. */
TEST(Small_FreezeRules, ARuleWithUntilEpochThawsItsParametersAtThatEpoch)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::vector<Train::FreezeRule> rules,
        Train::read_freeze_rules(
            freeze_section(R"([{"match": "stem.*", "until_epoch": 3,
                               "unfreeze_warmup_steps": 100}])"),
            "the freeze block"));

    ASSERT_EQ(rules.size(), 1u);
    EXPECT_EQ(rules.front().unfreeze_warmup_steps, 100);
    EXPECT_TRUE(Train::is_frozen_at(span_of(rules), "stem.weight", 2));
    EXPECT_FALSE(Train::is_frozen_at(span_of(rules), "stem.weight", 3));
}

/** @brief Tests that a file with no "freeze" key reads as no rule. */
TEST(Small_FreezeRules, ANullSectionReadsAsNoRule)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<Train::FreezeRule> rules,
                            Train::read_freeze_rules(Config::Value(), "the freeze block"));

    EXPECT_TRUE(rules.empty());
}

/** @brief Tests that a warmup on a rule that never thaws is refused. */
TEST(Small_FreezeRules, AWarmupOnARuleThatNeverThawsIsRefused)
{
    const auto read = Train::read_freeze_rules(
        freeze_section(R"([{"match": "stem.*", "unfreeze_warmup_steps": 10}])"),
        "the freeze block");

    SA_EXPECT_FAILURE(read, StatusCode::InvalidDescription, "warmup");
}

/** @brief Tests that a rule that matches no parameter name is refused by its pattern. */
TEST(Small_FreezeRules, ARuleThatNamesNoParameterIsRefusedByItsPattern)
{
    const std::vector<Train::FreezeRule> rules{{"encoder.*", std::nullopt, 0}};
    const std::vector<std::string> names{"decoder.weight"};

    const Status checked = Train::check_freeze_rules_used(
        span_of(rules), SushiRuntime::span<const std::string>(names.data(), names.size()));

    SA_EXPECT_FAILURE(checked, StatusCode::InvalidDescription, "'encoder.*'");
}

/** @brief Tests that a frozen layer takes no slot and gradient and keeps its values. */
TEST_F(Medium_FrozenParameters, AFrozenLayerTakesNoSlotAndNoGradientAndKeepsItsValues)
{
    MLP model{NN::Linear{K_FEATURES, 12}, NN::ReLU{}, NN::Linear{12, K_CLASSES}};
    Data::SyntheticOptions data;
    data.batch_size = K_BATCH;
    data.batches = 1;
    data.features = K_FEATURES;
    data.classes = K_CLASSES;
    SA_ASSERT_OK_AND_ASSIGN(auto dataset, Data::SyntheticClassification::make(backend(), data));
    // The first trace declares the parameters the rules name.
    SA_EXPECT_OK(Train::build_classifier(model, K_BATCH, K_FEATURES, K_CLASSES));
    const std::vector<Train::FreezeRule> rules{{"0.*", std::nullopt, 0}};
    SA_EXPECT_OK(Train::apply_freeze_rules(model, span_of(rules), 0));

    SA_ASSERT_OK_AND_ASSIGN(const Train::TrainingGraph built,
                            Train::build_classifier(model, K_BATCH, K_FEATURES, K_CLASSES));
    SA_ASSERT_OK_AND_ASSIGN(auto state, NN::ModelState::create(*engine, model));
    Graph::TensorPool pool(*engine);
    SA_ASSERT_OK_AND_ASSIGN(auto slots, Train::bind_parameters(backend(), built, state, pool));
    SA_EXPECT_OK(NN::initialize(backend(), state));
    for (const Train::ParameterBinding& binding : built.parameters)
    {
        const bool frozen = binding.name.rfind("0.", 0) == 0;
        EXPECT_EQ(binding.gradient == Graph::K_NO_VALUE, frozen) << binding.name;
    }
    ASSERT_EQ(slots.size(), 2u);
    EXPECT_EQ(slots[0].name, "2.weight");
    EXPECT_EQ(slots[1].name, "2.bias");

    const std::vector<double> frozen_before =
        SaTest::read_tensor(pool.tensor(built.parameters[0].value));
    const std::vector<double> trained_before = SaTest::read_tensor(slots[0].parameter);
    Optim::SGDOptions sgd;
    sgd.learning_rate = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(auto optimizer, Optim::SGD::make(backend(), slots, sgd));
    const auto objective = SaTest::classifier_objective(built);
    SA_ASSERT_OK_AND_ASSIGN(auto trainer,
                            Train::Trainer::make(backend(), built, pool, objective, *optimizer,
                                                 Train::TrainerOptions{}));
    Data::Batch batch;
    ASSERT_TRUE(SaTest::status_is_ok(dataset->read(0, batch)));
    SA_EXPECT_OK(trainer->run_step(batch));
    flush();

    EXPECT_EQ(SaTest::read_tensor(pool.tensor(built.parameters[0].value)), frozen_before);
    EXPECT_NE(SaTest::read_tensor(slots[0].parameter), trained_before);
}

/** @brief Tests that a trainable parameter no gradient reaches is still refused by name. */
TEST_F(Medium_FrozenParameters, ATrainableParameterWithoutAGradientIsRefused)
{
    MLP model{NN::Linear{K_FEATURES, 12}, NN::ReLU{}, NN::Linear{12, K_CLASSES}};
    SA_ASSERT_OK_AND_ASSIGN(Train::TrainingGraph built,
                            Train::build_classifier(model, K_BATCH, K_FEATURES, K_CLASSES));
    built.parameters[2].gradient = Graph::K_NO_VALUE;
    SA_ASSERT_OK_AND_ASSIGN(auto state, NN::ModelState::create(*engine, model));
    Graph::TensorPool pool(*engine);

    SA_EXPECT_FAILURE(Train::bind_parameters(backend(), built, state, pool).status(),
                      StatusCode::InvalidDescription, "'2.weight'", "receives no gradient");
}
