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
 * @brief Tests run_training_file over the tiny_yolo fixture: the anchor row and its lifecycle.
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
#include <vector>
#include <gtest/gtest.h>
#include "prepared_run_harness.hpp"
#include "stop_from_ask.hpp"
#include "tiny_run_files.hpp"
#include "tiny_yolo_files.hpp"
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/scratch_files/scratch_file.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace TinyRun = SushiAI::Apps::TinyRunTest;
namespace TinyYolo = SushiAI::Apps::TinyYoloTest;
namespace Prepared = SushiAI::Apps::PreparedTest;

namespace
{
    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_TrainingProgram : public SaTest::EngineTest {};

    /** @brief Gives each case that trains a whole model an engine of its own runtime. */
    class Large_TrainingProgram : public SaTest::EngineTest {};

    /** @brief Holds the key that draws every batch at 16 or 32; seed 7 draws 1, 0, 0, 1, 0. */
    constexpr const char* K_TWO_SIZES =
        R"(, "multi_scale": {"sizes": [[16, 16], [32, 32]], "every": 1})";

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

    /** @brief Replaces the one occurrence of @p from in @p text with @p to. */
    void replace_one(std::string& text, const std::string& from, const std::string& to)
    {
        text.replace(text.find(from), from.size(), to);
    }

    /**
     * @brief Returns the tiny_yolo training file of @p epochs epochs at version 7.
     * @param keys The members to add, each starting with a comma.
     */
    Config::TrainSpec lifecycle_spec(const std::filesystem::path& checkpoint, int epochs,
                                     const std::string& keys, const std::string& rate = "0.001")
    {
        std::string text = TinyYolo::training_text(checkpoint, epochs);
        replace_one(text, R"("sushiai_train": 4)", R"("sushiai_train": 7)");
        replace_one(text, R"("learning_rate": 0.001)", R"("learning_rate": )" + rate);
        text.insert(text.rfind('}'), keys);

        const Config::Value root =
            SaTest::require_value(Config::parse_json(text, "<test>"));
        return SaTest::require_value(
            Config::parse_train(root, "<test>", TinyYolo::fixture_directory()));
    }

    /**
     * @brief Returns the tiny_yolo training file of @p epochs epochs with the anchor-free model
     *        of one level and its objective.
     * @param keys The members to add, each starting with a comma.
     */
    Config::TrainSpec anchor_free_spec(const std::filesystem::path& checkpoint, int epochs,
                                       const std::string& keys)
    {
        std::string text = TinyYolo::training_text(checkpoint, epochs);
        replace_one(text, R"("sushiai_train": 4)", R"("sushiai_train": 7)");
        replace_one(text, R"("model": "model.json")", R"("model": "model_free.json")");
        replace_one(text, R"({"type": "anchor"})", R"({"type": "anchor_free"})");
        text.insert(text.rfind('}'), keys);

        const Config::Value root =
            SaTest::require_value(Config::parse_json(text, "<test>"));
        return SaTest::require_value(
            Config::parse_train(root, "<test>", TinyYolo::fixture_directory()));
    }

    /** @brief Returns the text of @p file. */
    std::string text_of(const std::filesystem::path& file)
    {
        std::ifstream source(file);
        return std::string(std::istreambuf_iterator<char>(source),
                           std::istreambuf_iterator<char>());
    }

    /**
     * @brief Writes @p model as model.json into @p folder and returns the training file of
     *        sushiai_train 7 over it.
     * @param members The members after "model", each starting with a comma.
     */
    Config::TrainSpec spec_in(const std::filesystem::path& folder, const std::string& model,
                              const std::string& members)
    {
        std::filesystem::create_directories(folder);
        std::ofstream(folder / "model.json") << model;
        const std::string text =
            R"({"sushiai_train": 7, "model": "model.json")" + members + "}";

        const Config::Value root = SaTest::require_value(Config::parse_json(text, "<test>"));
        return SaTest::require_value(Config::parse_train(root, "<test>", folder));
    }

    /**
     * @brief Returns the YOLO26 training file of 40 epochs over the four tiny_yolo images as
     *        one batch, with the example's model at 64 by 64 and two classes in @p folder.
     * @param sink The file the loss of each step is written to.
     */
    Config::TrainSpec small_yolo26_spec(const std::filesystem::path& folder,
                                        const std::filesystem::path& sink)
    {
        std::string model = text_of(std::filesystem::path(SA_REPOSITORY_ROOT) / "applications" /
                                    "examples" / "yolo26" / "model.json");
        replace_one(model, "[640, 640, 3]", "[64, 64, 3]");
        replace_one(model, R"("classes": 80)", R"("classes": 2)");

        std::string data = TinyYolo::data_block();
        replace_one(data, R"("batch_size": 2)", R"("batch_size": 4)");
        replace_one(data, R"("input": [16, 16])", R"("input": [64, 64])");
        return spec_in(folder, model,
                       R"(, "objective": {"type": "anchor_free", "box_gain": 7.5,
                               "class_gain": 0.5, "distribution_gain": 1.5, "l1_gain": 0.0},
                           "data": )" + data + R"(,
                           "optimizer": {"type": "sgd", "momentum": 0.9, "learning_rate": 0.01},
                           "epochs": 40, "seed": 7,
                           "metric_sinks": [{"type": "jsonl", "path": ")"
                           + sink.generic_string() + R"("}])");
    }

    /**
     * @brief Returns the tiny_yolo training file of one epoch at 16 by 24, validated on the
     *        same images, with the fixture's model at that size in @p folder.
     * @param sink The file the metrics are written to.
     */
    Config::TrainSpec non_square_spec(const std::filesystem::path& folder,
                                      const std::filesystem::path& sink)
    {
        std::string model = text_of(TinyYolo::fixture_directory() / "model.json");
        replace_one(model, "[16, 16, 3]", "[16, 24, 3]");

        std::string data = TinyYolo::data_block();
        replace_one(data, R"("input": [16, 16])", R"("input": [16, 24])");
        return spec_in(folder, model,
                       R"(, "objective": {"type": "anchor"},
                           "data": )" + data + R"(,
                           "validation": {"data": )" + data + R"(},
                           "optimizer": {"type": "sgd", "momentum": 0.9, "learning_rate": 0.001},
                           "epochs": 1, "seed": 7,
                           "metric_sinks": [{"type": "jsonl", "path": ")"
                           + sink.generic_string() + R"("}])");
    }

    /** @brief Returns the "loss" of one line of a JSONL sink. */
    double loss_of(const std::string& line)
    {
        const Config::Value record = SaTest::require_value(Config::parse_json(line, "<test>"));
        const Config::Value loss = SaTest::require_value(record.at("loss", "loss"));
        return SaTest::require_value(loss.as_real("loss"));
    }

    /** @brief Returns the lines of @p file, or none when it cannot be read. */
    std::vector<std::string> lines_of(const std::filesystem::path& file)
    {
        std::ifstream input(file);
        std::vector<std::string> lines;
        for (std::string line; std::getline(input, line);)
            lines.push_back(line);

        return lines;
    }

    /** @brief Counts the lines of @p lines that hold @p needle. */
    std::size_t count_holding(const std::vector<std::string>& lines, const std::string& needle)
    {
        std::size_t count = 0;
        for (const std::string& line : lines)
            count += line.find(needle) == std::string::npos ? 0 : 1;

        return count;
    }

    /**
     * @brief Returns the tiny_yolo training file of one update: batches of @p batch_size,
     *        @p accumulation of them an update.
     */
    Config::TrainSpec accumulating_spec(const std::filesystem::path& checkpoint, int batch_size,
                                        int accumulation)
    {
        std::string text = TinyYolo::training_text(checkpoint);
        replace_one(text, R"("sushiai_train": 4)", R"("sushiai_train": 7)");
        replace_one(text, R"("learning_rate": 0.001)", R"("learning_rate": 0.01)");
        replace_one(text, R"("batch_size": 2)",
                    R"("batch_size": )" + std::to_string(batch_size));
        text.insert(text.rfind('}'),
                    R"(, "grad_accum_steps": )" + std::to_string(accumulation));

        const Config::Value root =
            SaTest::require_value(Config::parse_json(text, "<test>"));
        return SaTest::require_value(
            Config::parse_train(root, "<test>", TinyYolo::fixture_directory()));
    }

    /** @brief Returns every weight and bias of @p checkpoint, read into a tiny_yolo state. */
    Result<std::vector<double>> weights_of(Prepared::RunHarness& harness,
                                           const std::filesystem::path& checkpoint)
    {
        NN::ModelState& state = harness.prepared->state;
        SA_TRY(IO::load_checkpoint(checkpoint, state));

        std::vector<double> values;
        for (const char* name : {"0.weight", "0.bias", "2.weight", "2.bias"})
        {
            SA_TRY_ASSIGN(SushiBLAS::Tensor* const tensor, state.tensor(name));
            const std::vector<double> read = SaTest::read_tensor(*tensor);
            values.insert(values.end(), read.begin(), read.end());
        }

        return values;
    }

    /** @brief Expects each value of @p split within 1e-5 of its value of @p whole. */
    void expect_near_each(const std::vector<double>& split, const std::vector<double>& whole)
    {
        ASSERT_EQ(split.size(), whole.size());
        for (std::size_t at = 0; at < whole.size(); ++at)
            EXPECT_NEAR(split[at], whole[at], 1e-5) << "value " << at;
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

/** @brief Tests that the anchor row ends behind the update a stop request is answered at. */
TEST_F(Medium_TrainingProgram, TheAnchorRowEndsOnAStopRequest)
{
    const SaTest::ScratchFile checkpoint("sushiai_training_program_anchor_stop.sushi");
    const Apps::StopTest::StopFromAsk stop(1);

    const TrainedRun run =
        train_capturing(backend(), TinyYolo::training_spec(checkpoint.path()), &stop);

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_TRUE(run.outcome.value().summary.interrupted);
    EXPECT_EQ(run.outcome.value().summary.progress.batch, 1u);
    EXPECT_EQ(run.outcome.value().optimizer_steps, 1u);
}

/**
 * @brief Tests that an anchor run takes a checkpoint policy, a metric sink, a spike guard,
 *        "save_on_signal" and a thaw in one file.
 */
TEST_F(Medium_TrainingProgram, AnAnchorRunTakesEveryLifecycleKey)
{
    const SaTest::ScratchDirectory scratch("sushiai_detection_lifecycle_keys");
    const std::filesystem::path sink = scratch.path() / "metrics.jsonl";
    const std::filesystem::path policy = scratch.path() / "kept";
    const Config::TrainSpec spec = lifecycle_spec(
        scratch.path() / "final.sushi", 2,
        R"(, "freeze": [{"match": "0.*", "until_epoch": 1}])"
        R"(, "checkpoint_policy": {"directory": ")" + policy.generic_string() + R"("})"
        R"(, "metric_sinks": [{"type": "jsonl", "path": ")" + sink.generic_string() + R"("}])"
        R"(, "spike_guard": {"sigma_threshold": 100.0, "warmup_steps": 1})"
        R"(, "save_on_signal": true)");
    const Apps::StopTest::StopFromAsk never(1000);

    const TrainedRun run = train_capturing(backend(), spec, &never);

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_EQ(run.outcome.value().optimizer_steps, 2 * TinyYolo::K_STEPS) << run.printed;
    EXPECT_EQ(lines_of(sink).size(), 2u);
    EXPECT_TRUE(std::filesystem::exists(policy / "last.sushi"));
    EXPECT_TRUE(std::filesystem::exists(policy / "best.sushi"));
}

/**
 * @brief Tests that an anchor-free run takes a checkpoint policy, a metric sink, a spike guard,
 *        "save_on_signal" and a thaw in one file.
 */
TEST_F(Medium_TrainingProgram, AnAnchorFreeRunTakesEveryLifecycleKey)
{
    const SaTest::ScratchDirectory scratch("sushiai_free_lifecycle_keys");
    const std::filesystem::path sink = scratch.path() / "metrics.jsonl";
    const std::filesystem::path policy = scratch.path() / "kept";
    const Config::TrainSpec spec = anchor_free_spec(
        scratch.path() / "final.sushi", 2,
        R"(, "freeze": [{"match": "0.*", "until_epoch": 1}])"
        R"(, "checkpoint_policy": {"directory": ")" + policy.generic_string() + R"("})"
        R"(, "metric_sinks": [{"type": "jsonl", "path": ")" + sink.generic_string() + R"("}])"
        R"(, "spike_guard": {"sigma_threshold": 100.0, "warmup_steps": 1})"
        R"(, "save_on_signal": true)");
    const Apps::StopTest::StopFromAsk never(1000);

    const TrainedRun run = train_capturing(backend(), spec, &never);

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_EQ(run.outcome.value().optimizer_steps, 2 * TinyYolo::K_STEPS) << run.printed;
    EXPECT_EQ(lines_of(sink).size(), 2u);
    EXPECT_TRUE(std::filesystem::exists(policy / "last.sushi"));
    EXPECT_TRUE(std::filesystem::exists(policy / "best.sushi"));
}

/** @brief Tests that an anchor run at 16 by 24 trains and evaluates at that size. */
TEST_F(Medium_TrainingProgram, ARunAtANonSquareSizeTrainsAndEvaluates)
{
    const SaTest::ScratchDirectory scratch("sushiai_detection_non_square");
    const std::filesystem::path sink = scratch.path() / "metrics.jsonl";
    const Config::TrainSpec spec = non_square_spec(scratch.path(), sink);

    const TrainedRun run = train_capturing(backend(), spec);

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_EQ(run.outcome.value().optimizer_steps, TinyYolo::K_STEPS) << run.printed;
    EXPECT_EQ(count_holding(lines_of(sink), "\"map50\""), 1u) << run.printed;
}

/**
 * @brief Tests that a YOLO26 run, one-to-many and one-to-one copies both, halves its loss on
 *        one batch of four images.
 */
TEST_F(Large_TrainingProgram, AYolo26RunOnOneBatchHalvesItsLoss)
{
    const SaTest::ScratchDirectory scratch("sushiai_yolo26_overfit");
    const std::filesystem::path sink = scratch.path() / "metrics.jsonl";
    const Config::TrainSpec spec = small_yolo26_spec(scratch.path(), sink);

    const TrainedRun run = train_capturing(backend(), spec);

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    const std::vector<std::string> lines = lines_of(sink);
    ASSERT_EQ(lines.size(), 40u) << run.printed;
    EXPECT_LT(loss_of(lines.back()), 0.5 * loss_of(lines.front())) << run.printed;
}

/**
 * @brief Tests that an anchor run writes both mAP columns each epoch, stops on patience over
 *        map50 and keeps the best checkpoint.
 *
 * At a rate of 1e-12 the second epoch measures what the first did, so a patience of 1 ends the
 * run of 5 epochs after the second.
 */
TEST_F(Medium_TrainingProgram, AnAnchorRunStopsOnPatienceOverItsMapAndKeepsTheBest)
{
    const SaTest::ScratchDirectory scratch("sushiai_detection_lifecycle_patience");
    const std::filesystem::path sink = scratch.path() / "metrics.jsonl";
    const std::filesystem::path policy = scratch.path() / "kept";
    const Config::TrainSpec spec = lifecycle_spec(
        scratch.path() / "final.sushi", 5,
        R"(, "validation": {"data": )" + TinyYolo::data_block() + "}"
        + R"(, "early_stopping": {"metric": "map50", "mode": "max", "patience": 1})"
        + R"(, "checkpoint_policy": {"directory": ")" + policy.generic_string()
        + R"(", "metric": "map50", "mode": "max", "save_last": false})"
        + R"(, "metric_sinks": [{"type": "jsonl", "path": ")" + sink.generic_string() + R"("}])",
        "1e-12");

    const TrainedRun run = train_capturing(backend(), spec);

    ASSERT_TRUE(run.outcome.has_value()) << run.outcome.status().message() << run.printed;
    EXPECT_EQ(run.outcome.value().optimizer_steps, 2 * TinyYolo::K_STEPS) << run.printed;
    const std::vector<std::string> lines = lines_of(sink);
    EXPECT_EQ(count_holding(lines, "\"validation\""), 2u);
    EXPECT_EQ(count_holding(lines, "\"map50\""), 2u);
    EXPECT_EQ(count_holding(lines, "\"map50_95\""), 2u);
    EXPECT_TRUE(std::filesystem::exists(policy / "best.sushi"));
    EXPECT_FALSE(std::filesystem::exists(policy / "last.sushi"));
}

/** @brief Tests that four batches of one image accumulate to the update of a batch of four. */
TEST_F(Medium_TrainingProgram, AnAccumulatingAnchorRunEqualsTheRunOfTheWholeBatch)
{
    const SaTest::ScratchDirectory scratch("sushiai_detection_lifecycle_accumulation");
    const std::filesystem::path whole = scratch.path() / "whole.sushi";
    const std::filesystem::path split = scratch.path() / "split.sushi";

    const TrainedRun one = train_capturing(backend(), accumulating_spec(whole, 4, 1));
    const TrainedRun four = train_capturing(backend(), accumulating_spec(split, 1, 4));

    ASSERT_TRUE(one.outcome.has_value()) << one.outcome.status().message() << one.printed;
    ASSERT_TRUE(four.outcome.has_value()) << four.outcome.status().message() << four.printed;
    EXPECT_EQ(one.outcome.value().optimizer_steps, 1u);
    EXPECT_EQ(four.outcome.value().optimizer_steps, 1u);
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Prepared::RunHarness> harness,
                            Prepared::make_run_harness(backend(), scratch.path() / "unused"));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> expected, weights_of(*harness, whole));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> accumulated, weights_of(*harness, split));
    expect_near_each(accumulated, expected);
}

/** @brief Tests that a multi-scale run of the data's size alone equals a run without the key. */
TEST_F(Medium_TrainingProgram, AMultiScaleRunOfTheDataSizeEqualsARunWithoutTheKey)
{
    const SaTest::ScratchDirectory scratch("sushiai_multi_scale_identity");
    const std::filesystem::path plain = scratch.path() / "plain.sushi";
    const std::filesystem::path scaled = scratch.path() / "scaled.sushi";

    const TrainedRun one = train_capturing(backend(), lifecycle_spec(plain, 2, ""));
    const TrainedRun two = train_capturing(
        backend(), lifecycle_spec(scaled, 2, R"(, "multi_scale": {"sizes": [[16, 16]]})"));

    ASSERT_TRUE(one.outcome.has_value()) << one.outcome.status().message() << one.printed;
    ASSERT_TRUE(two.outcome.has_value()) << two.outcome.status().message() << two.printed;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Prepared::RunHarness> harness,
                            Prepared::make_run_harness(backend(), scratch.path() / "unused"));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> expected, weights_of(*harness, plain));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> actual, weights_of(*harness, scaled));
    expect_near_each(actual, expected);
}

/** @brief Tests that a multi-scale run stopped mid-epoch and resumed ends as the whole run does. */
TEST_F(Medium_TrainingProgram, AResumedMultiScaleRunEndsWhereTheWholeRunDoes)
{
    const SaTest::ScratchDirectory scratch("sushiai_multi_scale_resume");
    const std::filesystem::path whole = scratch.path() / "whole.sushi";
    const std::filesystem::path cut = scratch.path() / "cut.sushi";
    const std::filesystem::path resumed = scratch.path() / "resumed.sushi";
    const Apps::StopTest::StopFromAsk stop(3);
    Config::TrainSpec after = lifecycle_spec(resumed, 3, K_TWO_SIZES);
    after.resume = cut;

    const TrainedRun straight = train_capturing(backend(), lifecycle_spec(whole, 4, K_TWO_SIZES));
    const TrainedRun first =
        train_capturing(backend(), lifecycle_spec(cut, 4, K_TWO_SIZES), &stop);
    const TrainedRun second = train_capturing(backend(), after);

    ASSERT_TRUE(straight.outcome.has_value()) << straight.outcome.status().message();
    ASSERT_TRUE(first.outcome.has_value()) << first.outcome.status().message();
    ASSERT_TRUE(second.outcome.has_value()) << second.outcome.status().message();
    EXPECT_EQ(second.outcome.value().optimizer_steps, straight.outcome.value().optimizer_steps);
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Prepared::RunHarness> harness,
                            Prepared::make_run_harness(backend(), scratch.path() / "unused"));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> expected, weights_of(*harness, whole));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> actual, weights_of(*harness, resumed));
    expect_near_each(actual, expected);
}

/** @brief Tests that a run that cannot train at other sizes refuses "multi_scale". */
TEST_F(Medium_TrainingProgram, ARunOfAClassifierRefusesMultiScale)
{
    const Config::TrainSpec spec =
        TinyRun::tiny_spec(R"(, "multi_scale": {"sizes": [[8, 8]]})", 7);

    const TrainedRun run = train_capturing(backend(), spec);

    SA_EXPECT_FAILURE(run.outcome, StatusCode::Unsupported, "'multi_scale'");
}
