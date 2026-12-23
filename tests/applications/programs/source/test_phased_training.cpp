/**************************************************************************/
/* test_phased_training.cpp                                               */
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
 * @file test_phased_training.cpp
 * @brief Tests that train_phases cuts a run at its thaws and rebuilds the step.
 * @author Mustafa Garip
 */

#include "phased_training.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>

#include "registries.hpp"
#include "run_preparation.hpp"
#include "tiny_run_files.hpp"

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace TinyRun = SushiAI::Apps::TinyRunTest;

namespace
{
    /** @brief The version of a training file that may state "freeze". */
    constexpr int K_FREEZE_VERSION = 7;

    /** @brief Freezes the first layer of the tiny model through the first epoch. */
    constexpr const char* K_THAW_AT_ONE =
        R"(, "freeze": [{"match": "0.*", "until_epoch": 1}])";

    /** @brief Records what one phase was given. */
    struct SeenPhase
    {
        std::int64_t from = 0;  /**< Its first epoch. */
        std::int64_t to = 0;    /**< Its last epoch. */
        std::size_t slots = 0;  /**< The parameters its optimizer steps. */
    };

    /** @brief Holds the file, the model and the build of the thawing tiny run. */
    class Medium_PhasedTraining : public SaTest::EngineTest
    {
        protected:
            /** @brief Prepares the tiny run whose first layer thaws after one epoch. */
            void prepare()
            {
                spec = TinyRun::tiny_spec(K_THAW_AT_ONE, K_FREEZE_VERSION);
                SA_ASSERT_OK_AND_ASSIGN(model, Config::load_model(spec.model_path));
                SA_ASSERT_OK_AND_ASSIGN(const Apps::Registries composed,
                                        Apps::compose_registries());
                registries = std::make_unique<Apps::Registries>(composed);
                SA_ASSERT_OK_AND_ASSIGN(
                    build, Apps::prepare_run(*registries, "<test>", spec, model, backend(),
                                             Apps::SetupScope::Step));
            }

            /** @brief Returns a training that records its phase into @p seen and reports it. */
            static Apps::PhaseTraining recording(std::vector<SeenPhase>& seen)
            {
                return [&seen](Apps::PreparedRun& run) -> Result<Apps::RunSummary>
                {
                    seen.push_back(SeenPhase{run.from_epoch, run.to_epoch,
                                             run.optimizer.parameter_count()});
                    Apps::RunSummary summary;
                    summary.compile_count = 1;
                    summary.progress = run.start;
                    return summary;
                };
            }

            Config::TrainSpec spec;
            Config::ModelSpec model;
            std::unique_ptr<Apps::Registries> registries;
            std::unique_ptr<Apps::RunBuild> build;
    };
} // namespace

/** @brief Tests that a thaw cuts the run and gives the thawed layer its slots. */
TEST_F(Medium_PhasedTraining, AThawCutsTheRunAndGivesTheThawedLayerItsSlots)
{
    prepare();
    ASSERT_NE(build, nullptr);
    std::vector<SeenPhase> seen;

    SA_ASSERT_OK_AND_ASSIGN(const Apps::PhasedSummary summary,
                            Apps::train_phases(*build, recording(seen), false, nullptr));

    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(seen[0].from, 1);
    EXPECT_EQ(seen[0].to, 1);
    EXPECT_EQ(seen[0].slots, 2u);
    EXPECT_EQ(seen[1].from, 2);
    EXPECT_EQ(seen[1].to, 2);
    EXPECT_EQ(seen[1].slots, 4u);
    EXPECT_EQ(summary.compiles, 2u);
}

/** @brief Tests that a run that cannot rebuild refuses a thaw inside it. */
TEST_F(Medium_PhasedTraining, ARunThatCannotRebuildRefusesAThawInsideIt)
{
    prepare();
    ASSERT_NE(build, nullptr);
    std::vector<SeenPhase> seen;

    SA_EXPECT_FAILURE(Apps::train_phases(*build, recording(seen), true, nullptr),
                      StatusCode::Unsupported, "thaws at epoch 1");
    EXPECT_TRUE(seen.empty());
}
