/**************************************************************************/
/* test_run_footprint.cpp                                                 */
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
 * @file test_run_footprint.cpp
 * @brief Tests the bytes a prepared run is measured to hold.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_run_footprint.md
 */

#include "run_footprint.hpp"

#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/memory_plan.hpp>

#include "registries.hpp"
#include "run_preparation.hpp"
#include "tiny_run_files.hpp"
#include "training_setup.hpp"

using namespace SushiAI;
namespace TinyRun = SushiAI::Apps::TinyRunTest;

namespace
{
    /** @brief The version of a training file that may state an average. */
    constexpr int K_AVERAGE_VERSION = 7;

    /** @brief Holds the tiny run's training file, its model file and the RunBuild over them. */
    struct PreparedTinyRun
    {
        Config::TrainSpec spec;                /**< The training file; outlives the build. */
        Config::ModelSpec model;               /**< The model file the training file names. */
        std::unique_ptr<Apps::RunBuild> build; /**< What prepare_run() built over the two. */
    };

    /** @brief Runs prepare_run() over the tiny run's file with @p members on @p backend. */
    Result<std::unique_ptr<PreparedTinyRun>> prepare_tiny(ExecutionBackend& backend,
                                                          const std::string& members)
    {
        std::unique_ptr<PreparedTinyRun> made = std::make_unique<PreparedTinyRun>();
        made->spec = TinyRun::tiny_spec(members, K_AVERAGE_VERSION);
        SA_TRY_ASSIGN(made->model, Config::load_model(made->spec.model_path));
        SA_TRY_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
        SA_TRY_ASSIGN(made->build, Apps::prepare_run(registries, "<test>", made->spec, made->model,
                                                     backend, Apps::SetupScope::Step));
        return Result<std::unique_ptr<PreparedTinyRun>>(std::move(made));
    }

    /** @brief Returns an arena of @p bytes. */
    Graph::Arena arena_of(std::size_t bytes)
    {
        Graph::Arena arena;
        arena.bytes = bytes;
        return arena;
    }
} // namespace

/** @brief Tests that the arena bytes are the sum over the arenas. */
TEST(Small_RunFootprint, TheArenaBytesAreTheSumOverTheArenas)
{
    Apps::RunFootprint footprint;
    footprint.arenas = {arena_of(1024), arena_of(512)};

    EXPECT_EQ(Apps::arena_bytes(footprint), 1536u);
    EXPECT_EQ(Apps::arena_bytes(Apps::RunFootprint()), 0u);
}

/** @brief Tests that the total adds every holder and the arenas. */
TEST(Small_RunFootprint, TheTotalAddsEveryHolderAndTheArenas)
{
    Apps::RunFootprint footprint;
    footprint.parameters = 1;
    footprint.buffers = 2;
    footprint.gradients = 4;
    footprint.optimizer_state = 8;
    footprint.kept_state = 16;
    footprint.arenas = {arena_of(32), arena_of(64)};

    EXPECT_EQ(Apps::total_bytes(footprint), 127u);
}

/** @brief Tests that the tiny run holds its parameters, a gradient each and two moments. */
TEST(Medium_RunFootprint, TheTinyRunHoldsItsParametersAGradientEachAndTwoMoments)
{
    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PreparedTinyRun> run,
                            prepare_tiny(backend, ""));

    SA_ASSERT_OK_AND_ASSIGN(const Apps::RunFootprint footprint,
                            Apps::measure_footprint(*run->build));

    EXPECT_EQ(footprint.parameters, 368u);
    EXPECT_EQ(footprint.buffers, 0u);
    EXPECT_EQ(footprint.gradients, 368u);
    EXPECT_EQ(footprint.optimizer_state, 736u);
    EXPECT_EQ(footprint.kept_state, 0u);
    EXPECT_FALSE(footprint.arenas.empty());
}

/** @brief Tests that the average of a file holds one more copy of the weights. */
TEST(Medium_RunFootprint, TheAverageOfAFileHoldsOneMoreCopyOfTheWeights)
{
    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<PreparedTinyRun> run,
        prepare_tiny(backend, R"(, "ema": {"decay": 0.5, "warmup_tau": 0})"));

    SA_ASSERT_OK_AND_ASSIGN(const Apps::RunFootprint footprint,
                            Apps::measure_footprint(*run->build));

    EXPECT_EQ(footprint.kept_state, 368u);
    EXPECT_EQ(footprint.optimizer_state, 736u);
}
