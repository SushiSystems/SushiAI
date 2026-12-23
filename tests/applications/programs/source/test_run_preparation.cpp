/**************************************************************************/
/* test_run_preparation.cpp                                               */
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
 * @file test_run_preparation.cpp
 * @brief Tests that prepare_run() starts the run where the training file says.
 * @author Mustafa Garip
 */

#include "run_preparation.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/loss_scaler.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/schedule_free_adamw.hpp>
#include <SushiAI/optim/weight_ema.hpp>
#include <SushiAI/scratch_files/scratch_file.hpp>

#include "prepared_run_harness.hpp"
#include "registries.hpp"
#include "run_preparation.hpp"
#include "tiny_run_files.hpp"
#include "tiny_yolo_files.hpp"
#include "training_program.hpp"
#include "training_setup.hpp"

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace Prepared = SushiAI::Apps::PreparedTest;
namespace TinyRun = SushiAI::Apps::TinyRunTest;
namespace TinyYolo = SushiAI::Apps::TinyYoloTest;

namespace
{
    /** @brief The version of a training file that may state its precision. */
    constexpr int K_PRECISION_VERSION = 7;

    /** @brief The members of a file that keeps a weight average of decay one half. */
    constexpr const char* K_AVERAGE = R"(, "ema": {"decay": 0.5, "warmup_tau": 0})";

    /** @brief The members of a file that narrows to half and starts its loss scale at 1024. */
    constexpr const char* K_FP16_AT_1024 =
        R"(, "precision": {"type": "fp16", "loss_scaling": {"initial": 1024}})";

    /** @brief Holds the tiny run's training file, its model file and the RunBuild over them. */
    /** @brief Returns the group each slot of @p optimizer names, in slot order. */
    std::vector<std::uint32_t> group_ids_of(const Optim::Optimizer& optimizer)
    {
        std::vector<std::uint32_t> ids;
        for (const Optim::ParameterSlot& slot : optimizer.parameters())
            ids.push_back(slot.group_id);
        return ids;
    }

    struct PreparedTinyRun
    {
        /** @brief The training file; outlives the build. */
        Config::TrainSpec spec;

        /** @brief The model file the training file names. */
        Config::ModelSpec model;

        /** @brief What prepare_run() built over the two. */
        std::unique_ptr<Apps::RunBuild> build;
    };

    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_RunPreparation : public SaTest::EngineTest
    {
        protected:
            /**
             * @brief Runs prepare_run() over the tiny run's file with @p members, its optimizer
             *        replaced by @p optimizer unless that is empty.
             */
            Result<std::unique_ptr<PreparedTinyRun>> prepare_tiny(const std::string& members,
                                                                  std::string_view optimizer = {})
            {
                std::unique_ptr<PreparedTinyRun> made = std::make_unique<PreparedTinyRun>();
                made->spec = TinyRun::tiny_spec(members, K_PRECISION_VERSION);
                if (!optimizer.empty())
                    made->spec.optimizer_type = std::string(optimizer);
                SA_TRY_ASSIGN(made->model, Config::load_model(made->spec.model_path));
                SA_TRY_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
                SA_TRY_ASSIGN(made->build,
                              Apps::prepare_run(registries, "<test>", made->spec, made->model,
                                                backend(), Apps::SetupScope::Step));
                return Result<std::unique_ptr<PreparedTinyRun>>(std::move(made));
            }
    };
} // namespace

/** @brief Tests that a file with no weights and no resume starts at its seed, batch 0, step 0. */
TEST_F(Medium_RunPreparation, AFileWithNoWeightsStartsAtItsSeedBeforeTheFirstBatch)
{
    const SaTest::ScratchFile checkpoint("sushiai_run_preparation_start.sushi");

    const auto harness = SaTest::require_value(Prepared::make_run_harness(backend(),
                                                                        checkpoint.path()));

    EXPECT_EQ(harness->prepared->start.seed, TinyYolo::K_SEED);
    EXPECT_EQ(harness->prepared->start.batch, 0u);
    EXPECT_EQ(harness->optimizer->step_count(), 0u);
}

/** @brief Tests that an fp16 file attaches a loss scaler at the scale the file states. */
TEST_F(Medium_RunPreparation, AnFp16FileAttachesALossScalerAtItsScale)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run,
                            prepare_tiny(K_FP16_AT_1024));

    const Optim::LossScaler* const scaler = run->build->optimizer().loss_scaler();

    ASSERT_NE(scaler, nullptr);
    EXPECT_EQ(scaler->scale(), 1024.0);
    EXPECT_NE(run->build->prepared().precision, nullptr);
}

/** @brief Tests that a file that states no precision attaches no scaler and no policy. */
TEST_F(Medium_RunPreparation, AFileWithoutPrecisionAttachesNoLossScaler)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run, prepare_tiny(""));

    EXPECT_EQ(run->build->optimizer().loss_scaler(), nullptr);
    EXPECT_EQ(run->build->prepared().precision, nullptr);
}

/** @brief Tests that a resumed fp16 run starts at the step count its checkpoint was saved at. */
TEST_F(Medium_RunPreparation, AnFp16RunResumesAtTheStepCountOfItsCheckpoint)
{
    const SaTest::ScratchFile checkpoint("sushiai_run_preparation_fp16_resume.sushi");
    const std::string path = checkpoint.path().generic_string();
    const Config::TrainSpec saving = TinyRun::tiny_spec(
        std::string(K_FP16_AT_1024) + R"(, "checkpoint": ")" + path + R"(")",
        K_PRECISION_VERSION);
    testing::internal::CaptureStdout();
    const Result<Apps::TrainingOutcome> saved =
        Apps::run_training_file("<test>", saving, backend());
    const std::string printed = testing::internal::GetCapturedStdout();
    ASSERT_TRUE(saved.has_value()) << saved.status().message() << printed;

    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<PreparedTinyRun> resumed,
        prepare_tiny(std::string(K_FP16_AT_1024) + R"(, "resume": ")" + path + R"(")"));

    EXPECT_EQ(resumed->build->optimizer().step_count(), saved.value().optimizer_steps);
}

/** @brief Tests that a file without parameter groups gives the optimizer the two role groups. */
TEST_F(Medium_RunPreparation, AFileWithoutParameterGroupsSortsItsSlotsByRole)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run, prepare_tiny(""));

    const Optim::Optimizer& optimizer = run->build->optimizer();

    ASSERT_EQ(optimizer.groups().size(), 2u);
    EXPECT_TRUE(optimizer.groups()[0].decays);
    EXPECT_FALSE(optimizer.groups()[1].decays);
}

/** @brief Tests that each rule of a file takes parameters and reaches the optimizer as a group. */
TEST_F(Medium_RunPreparation, TheParameterGroupsOfAFileReachTheOptimizer)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<PreparedTinyRun> run,
        prepare_tiny(R"(, "parameter_groups": [{"match": "*.bias", "lr_scale": 2},
                                               {"match": "*", "lr_scale": 0.25}])"));

    const Optim::Optimizer& optimizer = run->build->optimizer();

    ASSERT_EQ(optimizer.groups().size(), 3u);
    EXPECT_EQ(optimizer.groups()[1].lr_scale, 2.0);
    EXPECT_EQ(optimizer.groups()[2].lr_scale, 0.25);
}

/** @brief Tests that a rule over every name leaves no slot in the unmatched group. */
TEST_F(Medium_RunPreparation, ARuleOverEveryNameTakesEverySlot)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<PreparedTinyRun> run,
        prepare_tiny(R"(, "parameter_groups": [{"match": "*", "lr_scale": 0.25}])"));

    const std::vector<std::uint32_t> ids = group_ids_of(run->build->optimizer());

    EXPECT_EQ(ids, std::vector<std::uint32_t>(ids.size(), 1u));
}

/** @brief Tests that a rule that takes no parameter of the model refuses the run. */
TEST_F(Medium_RunPreparation, ARuleThatTakesNoParameterRefusesTheRun)
{
    SA_EXPECT_FAILURE(
        prepare_tiny(R"(, "parameter_groups": [{"match": "no_such_layer.*"}])"),
        StatusCode::InvalidDescription, "'no_such_layer.*'", "takes no parameter");
}

/** @brief Tests that a schedule-free optimizer evaluates with its own average. */
TEST_F(Medium_RunPreparation, AScheduleFreeRunHandsItsAverageOut)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run,
                            prepare_tiny("", Optim::K_SCHEDULE_FREE_ADAMW_TYPE));

    ASSERT_NE(run->build->averaged_weights(), nullptr);
    EXPECT_EQ(run->build->averaged_weights(), run->build->optimizer().evaluation_weights());
    EXPECT_EQ(run->build->average_description(), "schedule-free");
    EXPECT_EQ(run->build->prepared().after_update, nullptr);
}

/** @brief Tests that a schedule-free run takes a file of averaged weights with no "ema". */
TEST_F(Medium_RunPreparation, AScheduleFreeRunTakesAFileOfAveragedWeights)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run,
                            prepare_tiny(R"(, "averaged_weights": "averaged.sushi")",
                                         Optim::K_SCHEDULE_FREE_ADAMW_TYPE));

    EXPECT_NE(run->build->averaged_weights(), nullptr);
}

/** @brief Tests that a file of averaged weights with nothing to average them is refused. */
TEST_F(Medium_RunPreparation, AveragedWeightsWithoutAnAverageAreRefused)
{
    SA_EXPECT_FAILURE(prepare_tiny(R"(, "averaged_weights": "averaged.sushi")"),
                      StatusCode::InvalidDescription, "'averaged_weights'", "schedule-free");
}

/** @brief Tests that the average of a file is the recorder a run records behind its update. */
TEST_F(Medium_RunPreparation, TheAverageOfAFileIsRecordedBehindTheUpdate)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run, prepare_tiny(K_AVERAGE));

    ASSERT_NE(run->build->averaged_weights(), nullptr);
    ASSERT_NE(run->build->prepared().after_update, nullptr);
    EXPECT_EQ(dynamic_cast<const void*>(run->build->prepared().after_update),
              dynamic_cast<const void*>(run->build->averaged_weights()));
}

/** @brief Tests that the average of a file is what its checkpoints hold beside the optimizer. */
TEST_F(Medium_RunPreparation, TheAverageOfAFileIsAKeeperOfItsCheckpoints)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run, prepare_tiny(K_AVERAGE));

    ASSERT_EQ(run->build->prepared().keepers.size(), 1u);
    EXPECT_EQ(dynamic_cast<const void*>(run->build->prepared().keepers[0]),
              dynamic_cast<const void*>(run->build->averaged_weights()));
}

/** @brief Tests that a file without the key keeps no average and records nothing. */
TEST_F(Medium_RunPreparation, AFileWithoutAnAverageKeepsNone)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run, prepare_tiny(""));

    EXPECT_EQ(run->build->averaged_weights(), nullptr);
    EXPECT_EQ(run->build->average_description(), "none");
    EXPECT_EQ(run->build->prepared().after_update, nullptr);
    EXPECT_TRUE(run->build->prepared().keepers.empty());
}

/** @brief Tests that the header's text of an average states its decay and its cadence. */
TEST_F(Medium_RunPreparation, TheDescriptionOfAnAverageStatesItsDecayAndCadence)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run, prepare_tiny(K_AVERAGE));

    EXPECT_EQ(run->build->average_description(), "exponential, decay 0.5, every 1");
}

/** @brief Tests that the average of a fresh run starts at the weights the run starts with. */
TEST_F(Medium_RunPreparation, TheAverageOfAFreshRunStartsAtItsInitialisedWeights)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run, prepare_tiny(K_AVERAGE));
    ASSERT_EQ(run->build->prepared().keepers.size(), 1u);
    Optim::RunState kept;
    SA_EXPECT_OK(run->build->prepared().keepers[0]->append_run_state(kept));
    ASSERT_FALSE(kept.tensors.empty());
    const Optim::StateTensor& shadow = kept.tensors[0];
    const std::string followed = shadow.name.substr(Optim::K_EMA_STATE_PREFIX.size());
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* const live,
                            run->build->setup().state().tensor(followed));

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> weights, read_elements<float>(*live));

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> averaged,
                            read_elements<float>(shadow.tensor));

    EXPECT_EQ(averaged, weights);
    EXPECT_THAT(weights, ::testing::Contains(::testing::Ne(0.0f)));
}

/** @brief Tests that options the average refuses refuse the run. */
TEST_F(Medium_RunPreparation, AnAverageOfARefusedDecayRefusesTheRun)
{
    SA_EXPECT_FAILURE(prepare_tiny(R"(, "ema": {"decay": 2})"), StatusCode::InvalidDescription,
                      "ema", "'decay'");
}
