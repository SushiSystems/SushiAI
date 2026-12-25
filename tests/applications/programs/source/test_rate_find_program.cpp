/**************************************************************************/
/* test_rate_find_program.cpp                                             */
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
 * @file test_rate_find_program.cpp
 * @brief Tests what the range test of a training file builds, measures, refuses and prints.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_rate_find_program.md
 */

#include "rate_find_program.hpp"

#include <filesystem>
#include <sstream>
#include <string>

#include <gtest/gtest.h>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/train/loss_curve.hpp>
#include <SushiAI/train/rate_sweep.hpp>

#include "tiny_run_files.hpp"

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace TinyRun = SushiAI::Apps::TinyRunTest;

namespace
{
    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_RateFindProgram : public SaTest::EngineTest
    {

    };

    /** @brief Returns a sweep of five steps from 2^-12 to 2^-4 that no loss ends early. */
    Train::RateSweepOptions short_sweep()
    {
        Train::RateSweepOptions sweep;
        sweep.min_rate = 0.000244140625;
        sweep.max_rate = 0.0625;
        sweep.steps = 5;
        sweep.stop_factor = 1e30;
        return sweep;
    }

    /** @brief Returns a value that is not null, as a section a file states. */
    Config::Value stated_section()
    {
        return SaTest::require_value(Config::parse_json("{}", "<test>"));
    }

    /** @brief Returns an outcome of three points with a suggestion, as a sweep leaves it. */
    Apps::RateFindOutcome printed_outcome()
    {
        Apps::RateFindOutcome outcome;
        outcome.curve.points = {Train::SweepPoint{0.25, 2.0, 2.0},
                                Train::SweepPoint{0.5, 1.5, 1.75},
                                Train::SweepPoint{1.0, 3.0, 2.5}};
        outcome.suggestion = Train::RateSuggestion{0.25, 0.5, 0.05};
        outcome.compile_count = 1;
        outcome.learnable_scalars = 92;
        outcome.weights = "initialised";
        outcome.objective = "cross_entropy";
        outcome.data = "rings (2 x 8)";
        return outcome;
    }

    /** @brief Returns what print_rate_find writes for @p outcome over the tiny file. */
    std::string printed(const Apps::RateFindOutcome& outcome)
    {
        std::ostringstream out;
        Apps::print_rate_find(out, "tiny.json", TinyRun::tiny_spec(""), short_sweep(), outcome);
        return out.str();
    }
} // namespace

/** @brief Tests that the checkpoint a file resumes becomes the weights the sweep starts from. */
TEST(Small_SweepSpec, AResumeBecomesTheWeights)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.resume = "runs/last.sushi";

    const Config::TrainSpec swept = Apps::sweep_spec(spec);

    EXPECT_EQ(swept.weights, "runs/last.sushi");
    EXPECT_TRUE(swept.resume.empty());
}

/** @brief Tests that the weights of a file that resumes nothing are kept. */
TEST(Small_SweepSpec, TheWeightsOfAFileThatResumesNothingAreKept)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.weights = "start.sushi";

    EXPECT_EQ(Apps::sweep_spec(spec).weights, "start.sushi");
}

/** @brief Tests that what a run writes and watches is left out of the file a sweep builds. */
TEST(Small_SweepSpec, WhatARunWritesAndWatchesIsLeftOut)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.ema = stated_section();
    spec.early_stopping = stated_section();
    spec.checkpoint_policy = stated_section();
    spec.spike_guard = stated_section();
    spec.metric_sinks = stated_section();
    spec.validation.emplace();
    spec.checkpoint = "out/run.sushi";
    spec.averaged_weights = "out/averaged.sushi";
    spec.checkpoint_every.unit = Config::CheckpointUnit::Epochs;
    spec.checkpoint_every.count = 1;
    spec.save_on_signal = true;

    const Config::TrainSpec swept = Apps::sweep_spec(spec);

    EXPECT_TRUE(swept.ema.is_null());
    EXPECT_TRUE(swept.early_stopping.is_null());
    EXPECT_TRUE(swept.checkpoint_policy.is_null());
    EXPECT_TRUE(swept.spike_guard.is_null());
    EXPECT_TRUE(swept.metric_sinks.is_null());
    EXPECT_FALSE(swept.validation.has_value());
    EXPECT_TRUE(swept.checkpoint.empty());
    EXPECT_TRUE(swept.averaged_weights.empty());
    EXPECT_EQ(swept.checkpoint_every.unit, Config::CheckpointUnit::None);
    EXPECT_FALSE(swept.save_on_signal);
}

/** @brief Tests that a sweep ramps nothing: no warmup and no rule's start rate. */
TEST(Small_SweepSpec, AWarmupAndItsStartRatesAreLeftOut)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.warmup = stated_section();
    spec.parameter_groups = SaTest::require_value(Config::parse_json(
        R"([{"match": "*", "lr_scale": 2, "warmup_initial_lr": 0.1}])", "<test>"));

    const Config::TrainSpec swept = Apps::sweep_spec(spec);

    EXPECT_TRUE(swept.warmup.is_null());
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<Config::Value>& rules,
                            swept.parameter_groups.as_array("parameter_groups"));
    ASSERT_EQ(rules.size(), 1u);
    EXPECT_TRUE(rules.front().has("lr_scale"));
    EXPECT_FALSE(rules.front().has("warmup_initial_lr"));
}

/** @brief Tests that the model, the data, the optimizer and the update of a file are kept. */
TEST(Small_SweepSpec, WhatAStepIsBuiltFromIsKept)
{
    const Config::TrainSpec spec = TinyRun::tiny_spec(R"(, "grad_accum_steps": 2)", 7);

    const Config::TrainSpec swept = Apps::sweep_spec(spec);

    EXPECT_EQ(swept.model_path, spec.model_path);
    EXPECT_EQ(swept.objective_type, "cross_entropy");
    EXPECT_EQ(swept.optimizer_type, "adamw");
    EXPECT_EQ(swept.grad_accum_steps, 2);
    EXPECT_EQ(swept.seed, spec.seed);
}

/** @brief Tests that a file with a cluster section is refused before anything is built. */
TEST(Small_RateFindFile, AFileWithAClusterSectionIsRefused)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.cluster = stated_section();

    SA_EXPECT_FAILURE(Apps::check_rate_find_file("tiny.json", spec), StatusCode::Unsupported,
                      "'tiny.json' has a 'cluster' section");
}

/** @brief Tests that a file whose teacher is its own average is refused before it is built. */
TEST(Small_RateFindFile, AFileWithAnAveragedTeacherIsRefused)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.ema = stated_section();
    spec.teacher = Config::TeacherSpec();
    spec.teacher->averaged = true;

    SA_EXPECT_FAILURE(Apps::check_rate_find_file("tiny.json", spec), StatusCode::Unsupported,
                      "'tiny.json' has an averaged 'teacher'");
}

/** @brief Tests that a file that states both a start and a resume is refused. */
TEST(Small_RateFindFile, AFileWithTwoStartsIsRefused)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.weights = "a.sushi";
    spec.resume = "b.sushi";

    SA_EXPECT_FAILURE(Apps::check_rate_find_file("tiny.json", spec),
                      StatusCode::InvalidDescription);
}

/** @brief Tests that the sweep of the tiny file measures every step with one compiled step. */
TEST_F(Medium_RateFindProgram, TheSweepOfTheTinyFileMeasuresEveryStep)
{
    const Config::TrainSpec spec = TinyRun::tiny_spec("");

    SA_ASSERT_OK_AND_ASSIGN(const Apps::RateFindOutcome outcome,
                            Apps::find_rate_of_file("tiny.json", spec, backend(), short_sweep()));

    ASSERT_EQ(outcome.curve.points.size(), 5u);
    EXPECT_EQ(outcome.curve.points.front().rate, 0.000244140625);
    EXPECT_EQ(outcome.curve.points.back().rate, 0.0625);
    EXPECT_FALSE(outcome.curve.ended_early);
    EXPECT_EQ(outcome.compile_count, 1u);
    EXPECT_EQ(outcome.learnable_scalars, 92);
    EXPECT_EQ(outcome.weights, "initialised");
    EXPECT_EQ(outcome.objective, "cross_entropy");
    EXPECT_EQ(outcome.data, "rings (2 x 8)");
}

/** @brief Tests that a file that sums two batches into an update is swept update by update. */
TEST_F(Medium_RateFindProgram, AFileThatAccumulatesIsSweptUpdateByUpdate)
{
    const Config::TrainSpec spec = TinyRun::tiny_spec(R"(, "grad_accum_steps": 2)", 7);

    SA_ASSERT_OK_AND_ASSIGN(const Apps::RateFindOutcome outcome,
                            Apps::find_rate_of_file("tiny.json", spec, backend(), short_sweep()));

    EXPECT_EQ(outcome.curve.points.size(), 5u);
    EXPECT_EQ(outcome.compile_count, 1u);
}

/** @brief Tests that a sweep writes neither the checkpoint nor the sink of its file. */
TEST_F(Medium_RateFindProgram, ASweepWritesNoFile)
{
    const SaTest::ScratchDirectory folder("sushiai_rate_find_program_no_file");
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.checkpoint = folder.path() / "run.sushi";
    spec.metric_sinks = SaTest::require_value(Config::parse_json(
        R"([{"type": "jsonl", "path": ")" + (folder.path() / "metrics.jsonl").generic_string()
            + R"("}])",
        "<test>"));

    SA_EXPECT_OK(Apps::find_rate_of_file("tiny.json", spec, backend(), short_sweep()));

    EXPECT_FALSE(std::filesystem::exists(folder.path() / "run.sushi"));
    EXPECT_FALSE(std::filesystem::exists(folder.path() / "metrics.jsonl"));
}

/** @brief Tests that a sweep outside its range is refused before the file is built. */
TEST_F(Medium_RateFindProgram, ASweepOutsideItsRangeIsRefusedBeforeTheFileIsBuilt)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.model_path = "no_such_model.json";
    Train::RateSweepOptions sweep = short_sweep();
    sweep.steps = 1;

    SA_EXPECT_FAILURE(Apps::find_rate_of_file("tiny.json", spec, backend(), sweep),
                      StatusCode::InvalidDescription, "'steps' is 1");
}

/** @brief Tests that the printed curve has a header, one line a point and the suggestion. */
TEST(Small_RateFindPrint, TheCurveIsPrintedWithItsHeaderItsPointsAndItsSuggestion)
{
    const std::string text = printed(printed_outcome());

    EXPECT_NE(text.find("sushiai lr-find\n"), std::string::npos) << text;
    EXPECT_NE(text.find("Config     : tiny.json\n"), std::string::npos) << text;
    EXPECT_NE(text.find("(92 learnable scalars)"), std::string::npos) << text;
    EXPECT_NE(text.find("Sweep      : 5 steps from 0.000244141 to 0.0625\n"), std::string::npos)
        << text;
    EXPECT_NE(text.find("     1    2.5000e-01      2.000000      2.000000\n"), std::string::npos)
        << text;
    EXPECT_NE(text.find("     3    1.0000e+00      3.000000      2.500000\n"), std::string::npos)
        << text;
    EXPECT_NE(text.find("steepest fall : rate 0.25\n"), std::string::npos) << text;
    EXPECT_NE(text.find("lowest loss   : rate 0.5\n"), std::string::npos) << text;
    EXPECT_NE(text.find("suggested     : \"learning_rate\": 0.05\n"), std::string::npos) << text;
    EXPECT_NE(text.find("\ncompiles: 1\n"), std::string::npos) << text;
    EXPECT_EQ(text.find("ended early"), std::string::npos) << text;
}

/** @brief Tests that an outcome without a suggestion prints why none is made. */
TEST(Small_RateFindPrint, AnOutcomeWithoutASuggestionPrintsItsReason)
{
    Apps::RateFindOutcome outcome = printed_outcome();
    outcome.suggestion.reset();
    outcome.unsuggested = "the loss never fell";

    const std::string text = printed(outcome);

    EXPECT_NE(text.find("no rate suggested: the loss never fell\n"), std::string::npos) << text;
    EXPECT_EQ(text.find("suggested     :"), std::string::npos) << text;
}

/** @brief Tests that a sweep that ended early says after how many of its steps. */
TEST(Small_RateFindPrint, AnEarlyEndIsPrinted)
{
    Apps::RateFindOutcome outcome = printed_outcome();
    outcome.curve.ended_early = true;

    const std::string text = printed(outcome);

    EXPECT_NE(text.find("ended early after 3 of 5 steps\n"), std::string::npos) << text;
}
