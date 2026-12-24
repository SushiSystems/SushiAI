/**************************************************************************/
/* test_worker_join_options.cpp                                           */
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
 * @file test_worker_join_options.cpp
 * @brief Tests worker_join_options(), which takes the secret of the training file.
 * @author Mustafa Garip
 */

#include <filesystem>
#include <gtest/gtest.h>
#include <SushiRuntime/distributed/worker_main.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/distribution/cluster_section.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>

#include "worker_join_options.hpp"

namespace
{
    using SushiRuntime::Distributed::WorkerOptions;
    using namespace SushiAI;

    /** @brief Returns a section whose "secret_file" is "cluster.secret", read below "conf". */
    Distribution::ClusterSection section_with_a_secret()
    {
        const Config::Value section = Test::require_value(Config::parse_json(
            R"({"listen": "0.0.0.0:7700", "secret_file": "cluster.secret", "replicas": [
                {"worker": "atlas", "rows": 4, "micro_batch": 2, "if_absent": "fail"}]})",
            "<test>"));
        return Test::require_value(
            Distribution::ClusterSection::read(section, std::filesystem::path("conf")));
    }
} // namespace

/** @brief Tests that a worker started without a secret file joins with the section's. */
TEST(Small_WorkerJoinOptions, RegressionAWorkerWithoutASecretFlagTakesTheFileOfTheSection)
{
    const WorkerOptions options =
        Apps::worker_join_options(WorkerOptions(), section_with_a_secret());

    EXPECT_EQ(options.secret_file, std::filesystem::path("conf") / "cluster.secret");
}

/** @brief Tests that a secret file the command line names is kept. */
TEST(Small_WorkerJoinOptions, ASecretFileOfTheCommandLineIsKept)
{
    WorkerOptions flags;
    flags.secret_file = "elsewhere/worker.secret";

    const WorkerOptions options = Apps::worker_join_options(flags, section_with_a_secret());

    EXPECT_EQ(options.secret_file, std::filesystem::path("elsewhere/worker.secret"));
}

/** @brief Tests that the name of the command line is kept beside the section's secret. */
TEST(Small_WorkerJoinOptions, TheNameOfTheCommandLineIsKept)
{
    WorkerOptions flags;
    flags.name = "bravo";

    const WorkerOptions options = Apps::worker_join_options(flags, section_with_a_secret());

    EXPECT_EQ(options.name, "bravo");
}
