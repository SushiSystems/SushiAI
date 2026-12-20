/**************************************************************************/
/* test_training_program.cpp                                              */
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
 * @file test_training_program.cpp
 * @brief Tests run_training_file over the tiny_yolo fixture: the anchor row and its checkpoint.
 * @author Mustafa Garip
 */

#include "training_program.hpp"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <gtest/gtest.h>
#include "stop_from_ask.hpp"
#include "tiny_run_files.hpp"
#include "tiny_yolo_files.hpp"
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/scratch_files/scratch_file.hpp>

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace TinyRun = SushiAI::Apps::TinyRunTest;
namespace TinyYolo = SushiAI::Apps::TinyYoloTest;

namespace
{
    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_TrainingProgram : public SaTest::EngineTest {};

    /** @brief Holds the outcome of a training run and what it printed. */
    struct TrainedRun
    {
        /** @brief What run_training_file returned. */
        Result<Apps::TrainingOutcome> outcome;

        /** @brief What the run wrote to standard output. */
        std::string printed;
    };

    /**
     * @brief Runs @p spec on @p engine and captures its standard output.
     * @param stop Ends the run when it says so; null never ends it.
     */
    TrainedRun train_capturing(SushiAI::RuntimeExecutionBackend& backend,
                               const Config::TrainSpec& spec,
                               const Apps::StopRequest* stop = nullptr)
    {
        testing::internal::CaptureStdout();
        Result<Apps::TrainingOutcome> outcome =
            Apps::run_training_file("<test>", spec, backend, stop);
        return TrainedRun{std::move(outcome), testing::internal::GetCapturedStdout()};
    }

    /** @brief Returns the tiny run's file at version 7 with its checkpoint at @p checkpoint. */
    Config::TrainSpec checkpointing_spec(const std::filesystem::path& checkpoint)
    {
        Config::TrainSpec spec = TinyRun::tiny_spec("", 7);
        spec.checkpoint = checkpoint;
        return spec;
    }

    /** @brief Returns the tiny run's file with an average of @p decay written to @p averaged. */
    Config::TrainSpec averaging_spec(const std::filesystem::path& averaged,
                                     const std::string& decay = "0.5")
    {
        return TinyRun::tiny_spec(R"(, "ema": {"decay": )" + decay +
                                      R"(, "warmup_tau": 0}, "averaged_weights": ")" +
                                      averaged.generic_string() + R"(")",
                                  7);
    }

    /** @brief Returns the bytes of the file at @p path. */
    std::string bytes_of(const std::filesystem::path& path)
    {
        std::ifstream in(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }

    /** @brief Runs the fixture with its checkpoint written to @p checkpoint. */
    TrainedRun train_to(SushiAI::RuntimeExecutionBackend& backend,
                       const std::filesystem::path& checkpoint)
    {
        return train_capturing(backend, TinyYolo::training_spec(checkpoint));
    }
} // namespace

/** @brief Tests that the anchor row takes the two updates of one epoch of two batches. */
TEST_F(Medium_TrainingProgram, TheAnchorRowTakesTwoOptimizerSteps)
{
    const SaTest::ScratchFile checkpoint("sushiai_training_program_steps.sushi");

    const TrainedRun run = train_to(backend(), checkpoint.path());

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_EQ(run.outcome.value().optimizer_steps, TinyYolo::K_STEPS) << run.printed;
}

/** @brief Tests that the anchor row compiles one graph for all its updates. */
TEST_F(Medium_TrainingProgram, TheAnchorRowCompilesOnce)
{
    const SaTest::ScratchFile checkpoint("sushiai_training_program_compiles.sushi");

    const TrainedRun run = train_to(backend(), checkpoint.path());

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_EQ(run.outcome.value().summary.compile_count, 1u) << run.printed;
    EXPECT_NE(run.printed.find("compiles: 1"), std::string::npos) << run.printed;
}

/** @brief Tests that the anchor row writes the checkpoint its file names. */
TEST_F(Medium_TrainingProgram, TheAnchorRowWritesItsCheckpoint)
{
    const SaTest::ScratchFile checkpoint("sushiai_training_program_written.sushi");

    const TrainedRun run = train_to(backend(), checkpoint.path());

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_TRUE(std::filesystem::exists(checkpoint.path()));
}

/** @brief Tests that neither the header nor the checkpoint line counts zero learnable scalars. */
TEST_F(Medium_TrainingProgram, TheAnchorRowPrintsNoZeroScalarCount)
{
    const SaTest::ScratchFile checkpoint("sushiai_training_program_scalars.sushi");

    const TrainedRun run = train_to(backend(), checkpoint.path());

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_EQ(run.printed.find(" 0 learnable scalars"), std::string::npos) << run.printed;
    EXPECT_EQ(run.printed.find("(0 scalars)"), std::string::npos) << run.printed;
}

/** @brief Tests that a checkpoint in a folder that does not exist yet is written there. */
TEST_F(Medium_TrainingProgram, TheRunCreatesTheFolderOfItsCheckpoint)
{
    const SaTest::ScratchDirectory folder("sushiai_training_program_new_folder");
    const std::filesystem::path checkpoint = folder.path() / "nested" / "trained.sushi";

    const TrainedRun run = train_to(backend(), checkpoint);

    EXPECT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_TRUE(std::filesystem::exists(checkpoint));
}

/** @brief Tests that a checkpoint folder that cannot be created fails the run before it trains. */
TEST_F(Medium_TrainingProgram, ACheckpointFolderUnderAFileIsRefusedBeforeTheRunTrains)
{
    const SaTest::ScratchFile blocker("sushiai_training_program_blocker");
    std::ofstream(blocker.path()).put('x');
    const std::filesystem::path checkpoint = blocker.path() / "nested" / "trained.sushi";

    testing::internal::CaptureStdout();
    const Result<Apps::TrainingOutcome> trained =
        TinyYolo::train_the_fixture(backend(), checkpoint);
    const std::string printed = testing::internal::GetCapturedStdout();

    ASSERT_FALSE(trained.has_value()) << printed;
    EXPECT_TRUE(SaTest::status_names(trained.status(), StatusCode::InvalidFile,
                                     {"could not create", "the folder of the checkpoint"}));
    EXPECT_TRUE(printed.empty()) << printed;
}

/** @brief Tests that a file without a checkpoint trains the steps of its epoch. */
TEST_F(Medium_TrainingProgram, AFileWithoutACheckpointTrainsItsSteps)
{
    Config::TrainSpec spec = TinyYolo::training_spec("unused.sushi");
    spec.checkpoint.clear();

    const TrainedRun run = train_capturing(backend(), spec);

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_EQ(run.outcome.value().optimizer_steps, TinyYolo::K_STEPS) << run.printed;
}

/** @brief Tests that a file without a checkpoint prints no line about a written file. */
TEST_F(Medium_TrainingProgram, AFileWithoutACheckpointPrintsNoWroteLine)
{
    Config::TrainSpec spec = TinyYolo::training_spec("unused.sushi");
    spec.checkpoint.clear();

    const TrainedRun run = train_capturing(backend(), spec);

    EXPECT_EQ(run.printed.find("wrote "), std::string::npos) << run.printed;
}

/** @brief Tests that a version 7 file that states fp16 trains with one compile. */
TEST_F(Medium_TrainingProgram, AnFp16FileOfVersionSevenCompilesOnce)
{
    const Config::TrainSpec spec = TinyRun::tiny_spec(R"(, "precision": "fp16")", 7);

    const TrainedRun run = train_capturing(backend(), spec);

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_EQ(run.outcome.value().summary.compile_count, 1u) << run.printed;
    EXPECT_NE(run.printed.find("Precision  : fp16, loss scale from 65536"), std::string::npos)
        << run.printed;
}

/** @brief Tests that a file that names a file for its average writes the averaged weights. */
TEST_F(Medium_TrainingProgram, AFileWithAnAverageWritesItsAveragedWeights)
{
    const SaTest::ScratchFile averaged("sushiai_training_program_averaged.sushi");

    const TrainedRun run = train_capturing(backend(), averaging_spec(averaged.path()));

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_TRUE(std::filesystem::exists(averaged.path()));
    EXPECT_NE(run.printed.find("(averaged weights)"), std::string::npos) << run.printed;
}

/** @brief Tests that the header of a run names its average. */
TEST_F(Medium_TrainingProgram, AFileWithAnAveragePrintsItInItsHeader)
{
    const SaTest::ScratchFile averaged("sushiai_training_program_average_header.sushi");

    const TrainedRun run = train_capturing(backend(), averaging_spec(averaged.path()));

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_NE(run.printed.find("Average    : exponential, decay 0.5, every 1"),
              std::string::npos)
        << run.printed;
}

/** @brief Tests that the header of a run without an average says so. */
TEST_F(Medium_TrainingProgram, AFileWithoutAnAveragePrintsNone)
{
    const TrainedRun run = train_capturing(backend(), TinyRun::tiny_spec("", 7));

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_NE(run.printed.find("Average    : none"), std::string::npos) << run.printed;
}

/** @brief Tests that the file of the average holds the average and not the last weights. */
TEST_F(Medium_TrainingProgram, TheAveragedWeightsFollowTheDecayOfTheFile)
{
    const SaTest::ScratchFile fast("sushiai_training_program_average_fast.sushi");
    const SaTest::ScratchFile slow("sushiai_training_program_average_slow.sushi");

    const TrainedRun first = train_capturing(backend(), averaging_spec(fast.path(), "0.5"));
    const TrainedRun second = train_capturing(backend(), averaging_spec(slow.path(), "0.9"));

    ASSERT_TRUE(first.outcome.has_value()) << first.outcome.status().message();
    ASSERT_TRUE(second.outcome.has_value()) << second.outcome.status().message();
    EXPECT_NE(bytes_of(fast.path()), bytes_of(slow.path()));
}

/** @brief Tests that a run resumed after one epoch averages as the run of two epochs does. */
TEST_F(Medium_TrainingProgram, AResumedRunWritesTheAveragedWeightsOfTheUninterruptedOne)
{
    const SaTest::ScratchFile whole("sushiai_training_program_average_whole.sushi");
    const SaTest::ScratchFile resumed("sushiai_training_program_average_resumed.sushi");
    const SaTest::ScratchFile half("sushiai_training_program_average_half.sushi");
    Config::TrainSpec before = averaging_spec(resumed.path());
    before.epochs = 1;
    before.checkpoint = half.path();
    Config::TrainSpec after = averaging_spec(resumed.path());
    after.epochs = 1;
    after.resume = half.path();

    const TrainedRun straight = train_capturing(backend(), averaging_spec(whole.path()));
    const TrainedRun first = train_capturing(backend(), before);
    const TrainedRun second = train_capturing(backend(), after);

    ASSERT_TRUE(straight.outcome.has_value()) << straight.outcome.status().message();
    ASSERT_TRUE(first.outcome.has_value()) << first.outcome.status().message();
    ASSERT_TRUE(second.outcome.has_value()) << second.outcome.status().message();
    EXPECT_EQ(bytes_of(resumed.path()), bytes_of(whole.path()));
}

/** @brief Tests that the checkpoint of a run with an average needs the average to resume. */
TEST_F(Medium_TrainingProgram, ACheckpointOfARunWithAnAverageIsRefusedWithoutOne)
{
    const SaTest::ScratchFile averaged("sushiai_training_program_average_kept.sushi");
    const SaTest::ScratchFile half("sushiai_training_program_average_kept_run.sushi");
    Config::TrainSpec saving = averaging_spec(averaged.path());
    saving.checkpoint = half.path();
    const TrainedRun saved = train_capturing(backend(), saving);
    ASSERT_TRUE(saved.outcome.has_value()) << saved.outcome.status().message();
    Config::TrainSpec plain = TinyRun::tiny_spec("", 7);
    plain.resume = half.path();

    const TrainedRun resumed = train_capturing(backend(), plain);

    SA_EXPECT_FAILURE(resumed.outcome, StatusCode::Incompatible, "'ema.updates'");
}

/** @brief Tests that a run a stop request ended stands behind the update it was in. */
TEST_F(Medium_TrainingProgram, AnInterruptedRunStandsBehindTheUpdateItWasIn)
{
    const SaTest::ScratchFile file("sushiai_training_program_interrupted.sushi");
    const Apps::StopTest::StopFromAsk stop(1);

    const TrainedRun run = train_capturing(backend(), checkpointing_spec(file.path()), &stop);

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_TRUE(run.outcome.value().summary.interrupted);
    EXPECT_EQ(run.outcome.value().summary.progress.epoch, 0u);
    EXPECT_EQ(run.outcome.value().summary.progress.batch, 1u);
    EXPECT_EQ(run.outcome.value().optimizer_steps, 1u);
    EXPECT_NE(run.printed.find("interrupted: a resumed run goes on at batch 1 of epoch 0"),
              std::string::npos)
        << run.printed;
}

/** @brief Tests that a run no request ended says it was not interrupted. */
TEST_F(Medium_TrainingProgram, ARunThatRunsOutIsNotInterrupted)
{
    const Apps::StopTest::StopFromAsk never(1000);

    const TrainedRun run = train_capturing(backend(), TinyRun::tiny_spec("", 7), &never);

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_FALSE(run.outcome.value().summary.interrupted);
    EXPECT_EQ(run.printed.find("interrupted"), std::string::npos) << run.printed;
}

/** @brief Tests that an interrupted run, resumed, ends where the uninterrupted one does. */
TEST_F(Medium_TrainingProgram, AnInterruptedRunResumedWritesTheCheckpointOfTheWholeRun)
{
    const SaTest::ScratchFile whole("sushiai_training_program_stop_whole.sushi");
    const SaTest::ScratchFile cut("sushiai_training_program_stop_cut.sushi");
    const SaTest::ScratchFile resumed("sushiai_training_program_stop_resumed.sushi");
    const Apps::StopTest::StopFromAsk stop(1);
    Config::TrainSpec after = checkpointing_spec(resumed.path());
    after.resume = cut.path();

    const TrainedRun straight = train_capturing(backend(), checkpointing_spec(whole.path()));
    const TrainedRun first = train_capturing(backend(), checkpointing_spec(cut.path()), &stop);
    const TrainedRun second = train_capturing(backend(), after);

    ASSERT_TRUE(straight.outcome.has_value()) << straight.outcome.status().message();
    ASSERT_TRUE(first.outcome.has_value()) << first.outcome.status().message();
    ASSERT_TRUE(second.outcome.has_value()) << second.outcome.status().message();
    EXPECT_EQ(second.outcome.value().optimizer_steps, straight.outcome.value().optimizer_steps);
    EXPECT_EQ(bytes_of(resumed.path()), bytes_of(whole.path()));
}

/** @brief Tests that the anchor row refuses a stop request, which its loop never asks. */
TEST_F(Medium_TrainingProgram, TheAnchorRowRefusesAStopRequest)
{
    const SaTest::ScratchFile checkpoint("sushiai_training_program_anchor_stop.sushi");
    const Apps::StopTest::StopFromAsk never(1000);

    const TrainedRun run =
        train_capturing(backend(), TinyYolo::training_spec(checkpoint.path()), &never);

    SA_EXPECT_FAILURE(run.outcome, StatusCode::Unsupported, "anchor-based detection",
                      "does not end on a signal", "'save_on_signal'");
}
