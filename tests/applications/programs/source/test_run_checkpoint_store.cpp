/**************************************************************************/
/* test_run_checkpoint_store.cpp                                          */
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
 * @file test_run_checkpoint_store.cpp
 * @brief Tests RunCheckpointStore: the run checkpoint it writes and the file it removes.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_run_checkpoint_store.md
 */

#include <filesystem>
#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/run_checkpoint.hpp>
#include <SushiAI/io/run_progress.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>

#include "registries.hpp"
#include "run_checkpoint_store.hpp"
#include "run_preparation.hpp"
#include "tiny_run_files.hpp"
#include "training_run.hpp"
#include "training_setup.hpp"

using namespace SushiAI;

// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace TinyRun = SushiAI::Apps::TinyRunTest;

namespace
{
    /** @brief Holds the tiny run's files and the RunBuild over them. */
    struct PreparedTinyRun
    {
        Config::TrainSpec spec;                /**< The training file; outlives the build. */
        Config::ModelSpec model;               /**< The model file the training file names. */
        std::unique_ptr<Apps::RunBuild> build; /**< What prepare_run() built over the two. */
    };

    /** @brief Gives each case an engine and a folder of its own that is removed behind it. */
    class Medium_RunCheckpointStore : public SaTest::EngineTest
    {
        protected:
            /** @brief Runs prepare_run() over the tiny run's file at version 7. */
            Result<std::unique_ptr<PreparedTinyRun>> prepare_tiny()
            {
                std::unique_ptr<PreparedTinyRun> made = std::make_unique<PreparedTinyRun>();
                made->spec = TinyRun::tiny_spec("", 7);
                SA_TRY_ASSIGN(made->model, Config::load_model(made->spec.model_path));
                SA_TRY_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
                SA_TRY_ASSIGN(made->build,
                              Apps::prepare_run(registries, "<test>", made->spec, made->model,
                                                backend(), Apps::SetupScope::Step));
                return Result<std::unique_ptr<PreparedTinyRun>>(std::move(made));
            }

            /** @brief Returns the progress of a run behind its second epoch and fifth step. */
            static IO::RunProgress progress_of(const Apps::PreparedRun& run)
            {
                IO::RunProgress progress;
                progress.seed = run.start.seed;
                progress.step_runs = 5;
                progress.epoch = 2;
                progress.batch = 0;
                return progress;
            }

            /** @brief Names the folder of the case that is running. */
            const std::string folder_name_ =
                std::string("sushiai_run_checkpoint_store_") +
                ::testing::UnitTest::GetInstance()->current_test_info()->name();

            /** @brief The folder the case writes into. */
            SaTest::ScratchDirectory folder_{folder_name_.c_str()};
    };
} // namespace

/** @brief Tests that removing a checkpoint that is not there succeeds. */
TEST(Small_RunCheckpointStore, RemovingAnAbsentFileSucceeds)
{
    Apps::RunCheckpointStore store;

    SA_EXPECT_OK(store.remove(std::filesystem::temp_directory_path() /
                              "sushiai_run_checkpoint_store_absent.sushi"));
}

/** @brief Tests that a save creates the folders above its file and writes the progress set. */
TEST_F(Medium_RunCheckpointStore, ASaveCreatesItsFolderAndWritesTheProgress)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> made, prepare_tiny());
    const Apps::PreparedRun& run = made->build->prepared();
    const std::filesystem::path file = folder_.path() / "nested" / "epoch.sushi";
    Apps::RunCheckpointStore store;
    store.bind(run);
    store.set_progress(progress_of(run));

    SA_EXPECT_OK(store.save(file));

    IO::RunProgress read;
    SA_EXPECT_OK(IO::load_run_checkpoint(file, run.state, run.optimizer, &read, run.keepers));
    EXPECT_EQ(read.epoch, 2u);
    EXPECT_EQ(read.step_runs, 5u);
    EXPECT_EQ(read.batch, 0u);
}

/** @brief Tests that a removal deletes a file the store wrote. */
TEST_F(Medium_RunCheckpointStore, ARemovalDeletesAWrittenFile)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> made, prepare_tiny());
    const Apps::PreparedRun& run = made->build->prepared();
    const std::filesystem::path file = folder_.path() / "epoch.sushi";
    Apps::RunCheckpointStore store;
    store.bind(run);
    store.set_progress(progress_of(run));
    SA_EXPECT_OK(store.save(file));
    const bool was_written = std::filesystem::exists(file);

    SA_EXPECT_OK(store.remove(file));

    EXPECT_TRUE(was_written);
    EXPECT_FALSE(std::filesystem::exists(file));
}
