/**************************************************************************/
/* test_decision_session.cpp                                              */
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
 * @file test_decision_session.cpp
 * @brief Tests that DecisionSession starts from drawn weights, and refuses a training file it does
 *        not run and token ids past the embedding of its model.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/engine_fixture/test_environment.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/language/datasets/decision_dataset.hpp>
#include <SushiAI/language/datasets/decision_file.hpp>
#include <SushiAI/language/decision_models/decision_model.hpp>
#include <SushiAI/language/decision_models/decision_predictions.hpp>
#include <SushiAI/language/decision_models/decision_session.hpp>
#include <SushiAI/language/decision_models/decision_set.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/train/objective_registry.hpp>
#include "decision_fixture.hpp"

using namespace SushiAI;
using namespace SushiAI::Language::DecisionModels;
using DecisionTest::example_file;
using DecisionTest::K_TRAIN_SEED;
using DecisionTest::make_split;
// SaTest stays reachable inside a TEST_F body; see tests/language/decision_models/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Provides the engine for the cases that read the example files and a dataset. */
    class Medium_DecisionSession : public SaTest::EngineTest
    {
        protected:
            /** @brief Counts the ids of a vocabulary one past the embedding of the example model. */
            static constexpr std::int32_t K_LARGER_VOCABULARY = K_DECISION_SET_VOCABULARY + 1;

            /** @brief Returns the options of a session over the two example files. */
            static Result<DecisionSessionOptions> example_options(
                const DecisionTest::Registries& registries)
            {
                DecisionSessionOptions options;
                options.nodes = &registries.nodes;
                options.objectives = &registries.objectives;
                SA_TRY_ASSIGN(options.model, Config::load_model(example_file("model.json")));
                SA_TRY_ASSIGN(options.train, Config::load_train(example_file("train.json")));

                return options;
            }

            /**
             * @brief Returns one batch under @p folder whose file states K_LARGER_VOCABULARY; every
             *        id is still a row of the embedding.
             */
            static Result<std::unique_ptr<Language::Datasets::DecisionDataset>>
            make_larger_vocabulary(const std::filesystem::path& folder)
            {
                SA_TRY(make_split(folder, "small.sadc", K_TRAIN_SEED, K_TEST_EXTENTS.batch));
                SA_TRY_ASSIGN(const Language::Datasets::DecisionFile small,
                              Language::Datasets::read_decision_file(folder / "small.sadc"));
                const std::filesystem::path larger = folder / "larger.sadc";
                SA_TRY(Language::Datasets::write_decision_file(
                    larger,
                    SushiRuntime::span<const Language::Datasets::DecisionRecord>(
                        small.records.data(), small.records.size()),
                    K_LARGER_VOCABULARY));

                Language::Datasets::DecisionDatasetOptions options;
                options.batch_size = K_TEST_EXTENTS.batch;
                options.shape = {K_TEST_EXTENTS.window, K_TEST_EXTENTS.options};

                return Language::Datasets::DecisionDataset::make(
                    SaTest::TestEnvironment::engine(), larger, options);
            }
    };
} // namespace

/** @brief Tests that a session refuses a training file that states what it does not run. */
TEST_F(Medium_DecisionSession, ASessionRefusesAFileThatStatesAScheduleOrAStart)
{
    const SaTest::ScratchDirectory scratch("sushiai_decision_refusals");
    std::filesystem::create_directories(scratch.path());
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Language::Datasets::DecisionDataset> dataset,
        make_split(scratch.path(), "refusals.sadc", K_TRAIN_SEED, K_TEST_EXTENTS.batch));
    const NN::NodeRegistry nodes{};
    const Train::ObjectiveRegistry objectives{};
    DecisionSessionOptions scheduled;
    scheduled.nodes = &nodes;
    scheduled.objectives = &objectives;
    SA_ASSERT_OK_AND_ASSIGN(scheduled.model, Config::load_model(example_file("model.json")));
    SA_ASSERT_OK_AND_ASSIGN(scheduled.train, Config::load_train(example_file("train.json")));
    DecisionSessionOptions resumed = scheduled;
    scheduled.train.schedule = Config::Value::object({"type"}, {Config::Value::string("cosine")});
    resumed.train.resume = "previous.sushi";

    SA_EXPECT_FAILURE(DecisionSession::make(SaTest::TestEnvironment::backend(), scheduled,
                                            *dataset),
                      StatusCode::Unsupported, "'schedule'");
    SA_EXPECT_FAILURE(DecisionSession::make(SaTest::TestEnvironment::backend(), resumed,
                                            *dataset),
                      StatusCode::Unsupported, "'resume'");
}

/** @brief Tests that a session starts from drawn weights: its answers depend on the question. */
TEST_F(Medium_DecisionSession, AnUntrainedSessionAnswersTheQuestionsOfABatchDifferently)
{
    const SaTest::ScratchDirectory scratch("sushiai_decision_first_weights");
    std::filesystem::create_directories(scratch.path());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<DecisionTest::Registries> registries,
                            DecisionTest::make_registries());
    SA_ASSERT_OK_AND_ASSIGN(const DecisionSessionOptions options, example_options(*registries));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Language::Datasets::DecisionDataset> dataset,
        make_split(scratch.path(), "first_weights.sadc", K_TRAIN_SEED, K_TEST_EXTENTS.batch));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<DecisionSession> session,
        DecisionSession::make(SaTest::TestEnvironment::backend(), options, *dataset));

    SA_ASSERT_OK_AND_ASSIGN(const DecisionPredictions answers, session->predict(*dataset));

    const auto logits = std::minmax_element(answers.yes_no_logits.begin(),
                                            answers.yes_no_logits.end());
    EXPECT_LT(*logits.first, *logits.second);
}

/** @brief Tests that a session refuses to train on a file whose vocabulary passes the embedding. */
TEST_F(Medium_DecisionSession, ASessionRefusesATrainingFileWithAVocabularyPastTheEmbedding)
{
    const SaTest::ScratchDirectory scratch("sushiai_decision_vocabulary");
    std::filesystem::create_directories(scratch.path());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<DecisionTest::Registries> registries,
                            DecisionTest::make_registries());
    SA_ASSERT_OK_AND_ASSIGN(const DecisionSessionOptions options, example_options(*registries));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Language::Datasets::DecisionDataset> larger,
        make_larger_vocabulary(scratch.path()));

    SA_EXPECT_FAILURE(DecisionSession::make(SaTest::TestEnvironment::backend(), options, *larger),
                      StatusCode::Incompatible, "'options'", "a vocabulary of 33 ids",
                      "a vocabulary of 32 ids");
}

/** @brief Tests that a session refuses to fit and to predict a file of such a vocabulary. */
TEST_F(Medium_DecisionSession, FitAndPredictRefuseAFileWithAVocabularyPastTheEmbedding)
{
    const SaTest::ScratchDirectory scratch("sushiai_decision_later_vocabulary");
    std::filesystem::create_directories(scratch.path());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<DecisionTest::Registries> registries,
                            DecisionTest::make_registries());
    SA_ASSERT_OK_AND_ASSIGN(const DecisionSessionOptions options, example_options(*registries));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Language::Datasets::DecisionDataset> training,
        make_split(scratch.path(), "train.sadc", K_TRAIN_SEED, K_TEST_EXTENTS.batch));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Language::Datasets::DecisionDataset> larger,
        make_larger_vocabulary(scratch.path()));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<DecisionSession> session,
        DecisionSession::make(SaTest::TestEnvironment::backend(), options, *training));

    SA_EXPECT_FAILURE(session->fit(*larger), StatusCode::Incompatible, "'options'",
                      "a vocabulary of 33 ids");
    SA_EXPECT_FAILURE(session->predict(*larger), StatusCode::Incompatible, "'options'",
                      "a vocabulary of 33 ids");
}
