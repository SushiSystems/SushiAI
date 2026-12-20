/**************************************************************************/
/* test_validation_pass.cpp                                               */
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
 * @file test_validation_pass.cpp
 * @brief Tests ValidationPass: when it is due, what it measures and the data it refuses.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_validation_pass.md
 */

#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>
#include <SushiAI/train/metrics.hpp>

#include "registries.hpp"
#include "run_preparation.hpp"
#include "tiny_run_files.hpp"
#include "training_setup.hpp"
#include "validation_pass.hpp"

using namespace SushiAI;

// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace TinyRun = SushiAI::Apps::TinyRunTest;

namespace
{
    /** @brief Counts the entries and the exits of an evaluation and changes no weight. */
    class CountingWeights final : public Optim::EvaluationWeights
    {
        public:
            /** @brief Counts one entry. */
            Status enter_evaluation(ExecutionBackend&) noexcept override
            {
                ++entered;
                return Status();
            }

            /** @brief Counts one exit. */
            Status leave_evaluation(ExecutionBackend&) noexcept override
            {
                ++left;
                return Status();
            }

            int entered = 0; /**< The entries so far. */
            int left = 0;    /**< The exits so far. */
    };

    /** @brief Holds the tiny run's files, the RunBuild over them and a validation of them. */
    struct ValidatedTinyRun
    {
        Config::TrainSpec spec;                /**< The training file; outlives the build. */
        Config::TrainSpec validated;           /**< The same file with a "validation". */
        Config::ModelSpec model;               /**< The model file the training file names. */
        Apps::Registries registries;           /**< The rows the data block is built from. */
        std::unique_ptr<Apps::RunBuild> build; /**< What prepare_run() built over the file. */
    };

    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_ValidationPass : public SaTest::EngineTest
    {
        protected:
            /**
             * @brief Prepares the tiny run and parses its file again with a validation of one
             *        batch of @p rows rows, evaluated every @p every_epochs epochs.
             */
            Result<std::unique_ptr<ValidatedTinyRun>> prepare_tiny(int rows, int every_epochs)
            {
                std::unique_ptr<ValidatedTinyRun> made = std::make_unique<ValidatedTinyRun>();
                made->spec = TinyRun::tiny_spec("", 7);
                made->validated = TinyRun::tiny_spec(
                    R"(, "validation": {"data": {"type": "rings", "batch_size": )" +
                        std::to_string(rows) + R"(, "batches": 2, "classes": 4, "seed": 11},
                        "every_epochs": )" + std::to_string(every_epochs) + "}",
                    7);
                SA_TRY_ASSIGN(made->model, Config::load_model(made->spec.model_path));
                SA_TRY_ASSIGN(made->registries, Apps::compose_registries());
                SA_TRY_ASSIGN(made->build,
                              Apps::prepare_run(made->registries, "<test>", made->spec,
                                                made->model, backend(), Apps::SetupScope::Step));
                return Result<std::unique_ptr<ValidatedTinyRun>>(std::move(made));
            }

            /** @brief Builds the pass of @p made over the setup of its build. */
            Result<std::unique_ptr<Apps::ValidationPass>> pass_of(
                ValidatedTinyRun& made, Optim::EvaluationWeights* weights = nullptr)
            {
                return Apps::ValidationPass::make(made.registries, *made.validated.validation,
                                                  made.spec, made.model, backend(),
                                                  made.build->setup(), weights);
            }
    };
} // namespace

/** @brief Tests that a pass is due at each multiple of its interval and at no other epoch. */
TEST_F(Medium_ValidationPass, APassIsDueAtEachMultipleOfItsInterval)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ValidatedTinyRun> made, prepare_tiny(8, 2));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::ValidationPass> pass, pass_of(*made));

    EXPECT_FALSE(pass->is_due(1));
    EXPECT_TRUE(pass->is_due(2));
    EXPECT_FALSE(pass->is_due(3));
    EXPECT_TRUE(pass->is_due(4));
}

/** @brief Tests that a pass measures the metric of the objective, a fraction of the rows. */
TEST_F(Medium_ValidationPass, APassMeasuresTheMetricOfTheObjective)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ValidatedTinyRun> made, prepare_tiny(8, 1));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::ValidationPass> pass, pass_of(*made));

    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics measured, pass->run());

    ASSERT_EQ(measured.all().size(), 1u);
    EXPECT_EQ(measured.all().front().name, Train::K_ACCURACY_METRIC);
    EXPECT_GE(measured.all().front().value, 0.0);
    EXPECT_LE(measured.all().front().value, 1.0);
}

/** @brief Tests that a second pass over unchanged weights measures what the first did. */
TEST_F(Medium_ValidationPass, ASecondPassOverUnchangedWeightsMeasuresTheSame)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ValidatedTinyRun> made, prepare_tiny(8, 1));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::ValidationPass> pass, pass_of(*made));
    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics first, pass->run());

    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics second, pass->run());

    EXPECT_DOUBLE_EQ(second.value_or(Train::K_ACCURACY_METRIC, -1.0),
                     first.value_or(Train::K_ACCURACY_METRIC, -2.0));
}

/** @brief Tests that a pass given evaluation weights enters them once and leaves them once. */
TEST_F(Medium_ValidationPass, APassEntersAndLeavesTheWeightsItIsGiven)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ValidatedTinyRun> made, prepare_tiny(8, 1));
    CountingWeights weights;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::ValidationPass> pass,
                            pass_of(*made, &weights));

    SA_EXPECT_OK(pass->run());

    EXPECT_EQ(weights.entered, 1);
    EXPECT_EQ(weights.left, 1);
}

/** @brief Tests that data of another batch size than the training's is refused. */
TEST_F(Medium_ValidationPass, DataOfAnotherBatchSizeIsRefused)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ValidatedTinyRun> made, prepare_tiny(4, 1));

    SA_EXPECT_FAILURE(pass_of(*made), StatusCode::InvalidDescription, "batches of 4",
                      "batches of 8", "'batch_size'");
}
