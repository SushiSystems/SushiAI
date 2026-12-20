/**************************************************************************/
/* test_training_inspection.cpp                                           */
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
 * @file test_training_inspection.cpp
 * @brief Tests what the dry run of a training file builds, reports, refuses and prints.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_training_inspection.md
 */

#include "training_inspection.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/memory_plan.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/objective_context.hpp>

#include "fusion_summary.hpp"
#include "model_inspection.hpp"
#include "run_footprint.hpp"
#include "tiny_run_files.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
namespace TinyRun = SushiAI::Apps::TinyRunTest;

namespace
{
    /** @brief The version of a training file that may state an average. */
    constexpr int K_AVERAGE_VERSION = 7;

    /** @brief Returns a value that is not null, as a section a file states. */
    Config::Value stated_section()
    {
        return SaTest::require_value(Config::parse_json("{}", "<test>"));
    }

    /** @brief Returns the state of a model of one float32 parameter of extents [2, 3]. */
    Apps::ModelInspection one_weight()
    {
        NN::StateEntry weight;
        weight.name = "weight";
        weight.kind = NN::StateKind::Parameter;
        weight.shape = Shape{2, 3};
        weight.dtype = DType::Float32;
        return Apps::total_state(SushiRuntime::span<const NN::StateEntry>(&weight, 1));
    }

    /**
     * @brief Returns an inspection built by hand: 24 bytes of parameters and of gradients, 48
     *        of optimizer state and one activation arena of 2048 bytes, 2144 bytes in all.
     */
    Apps::TrainingInspection printed_inspection()
    {
        Apps::TrainingInspection inspection;
        inspection.model = one_weight();
        inspection.footprint.parameters = 24;
        inspection.footprint.gradients = 24;
        inspection.footprint.optimizer_state = 48;
        Graph::Arena arena;
        arena.lifetime = Graph::Lifetime::Activation;
        arena.bytes = 2048;
        arena.buffers = 3;
        arena.unpacked_bytes = 4096;
        inspection.footprint.arenas.push_back(arena);
        inspection.outputs.push_back(Train::OutputShape{"logits", Shape{8, 4}});
        inspection.objective = "cross_entropy";
        inspection.data = "rings (2 x 8)";
        inspection.precision = "fp32";
        inspection.average = "none";
        inspection.fusion_enabled = true;
        inspection.nodes_before = 12;
        inspection.nodes_after = 10;
        inspection.fused.push_back(Apps::FusedCount{"gemm+bias", 2});
        inspection.declined.push_back(
            Apps::DeclineCount{"gemm+bias+relu", Graph::FusionDecline::ValueIsObserved, 1});
        return inspection;
    }

    /** @brief Returns what print_training_inspection writes for @p inspection and @p budget. */
    std::string printed(const Apps::TrainingInspection& inspection,
                        std::optional<std::uint64_t> budget)
    {
        std::ostringstream out;
        Apps::print_training_inspection(out, "tiny.json", TinyRun::tiny_spec(""), inspection,
                                        budget);
        return out.str();
    }
} // namespace

/** @brief Tests that the file of a dry run opens no sink and reads no weights. */
TEST(Small_InspectedSpec, ADryRunOpensNoSinkAndReadsNoWeights)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.metric_sinks = stated_section();
    spec.weights = "start.sushi";

    const Config::TrainSpec quiet = Apps::inspected_spec(spec);

    EXPECT_TRUE(quiet.metric_sinks.is_null());
    EXPECT_TRUE(quiet.weights.empty());
}

/** @brief Tests that the file of a dry run resumes no checkpoint. */
TEST(Small_InspectedSpec, ADryRunResumesNoCheckpoint)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.resume = "runs/last.sushi";

    EXPECT_TRUE(Apps::inspected_spec(spec).resume.empty());
}

/** @brief Tests that what the run holds memory for stays in the file of a dry run. */
TEST(Small_InspectedSpec, WhatTheRunHoldsMemoryForIsKept)
{
    Config::TrainSpec spec = TinyRun::tiny_spec(R"(, "grad_accum_steps": 2)", K_AVERAGE_VERSION);
    spec.ema = stated_section();
    spec.validation.emplace();

    const Config::TrainSpec quiet = Apps::inspected_spec(spec);

    EXPECT_FALSE(quiet.ema.is_null());
    EXPECT_TRUE(quiet.validation.has_value());
    EXPECT_EQ(quiet.grad_accum_steps, 2);
    EXPECT_EQ(quiet.model_path, spec.model_path);
    EXPECT_EQ(quiet.optimizer_type, "adamw");
}

/** @brief Tests that a file with a cluster section is refused before anything is built. */
TEST(Small_InspectedFile, AFileWithAClusterSectionIsRefused)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.cluster = stated_section();

    SA_EXPECT_FAILURE(Apps::check_inspected_file("tiny.json", spec), StatusCode::Unsupported,
                      "'tiny.json' has a 'cluster' section");
}

/** @brief Tests that a file that states both a start and a resume is refused. */
TEST(Small_InspectedFile, AFileWithTwoStartsIsRefused)
{
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.weights = "a.sushi";
    spec.resume = "b.sushi";

    SA_EXPECT_FAILURE(Apps::check_inspected_file("tiny.json", spec),
                      StatusCode::InvalidDescription);
}

/** @brief Tests that the dry run of the tiny file reports its model, its data and its bytes. */
TEST(Medium_TrainingInspection, TheDryRunOfTheTinyFileReportsItsModelItsDataAndItsBytes)
{
    HostExecutionBackend backend;
    const Config::TrainSpec spec = TinyRun::tiny_spec("");

    SA_ASSERT_OK_AND_ASSIGN(const Apps::TrainingInspection inspection,
                            Apps::inspect_training_file("tiny.json", spec, backend));

    EXPECT_EQ(inspection.model.parameters.tensors, 4u);
    EXPECT_EQ(inspection.model.parameters.scalars, 92);
    EXPECT_EQ(inspection.objective, "cross_entropy");
    EXPECT_EQ(inspection.data, "rings (2 x 8)");
    EXPECT_EQ(inspection.average, "none");
    EXPECT_EQ(inspection.footprint.parameters, 368u);
    EXPECT_EQ(inspection.footprint.gradients, 368u);
    EXPECT_EQ(inspection.footprint.optimizer_state, 736u);
    ASSERT_FALSE(inspection.outputs.empty());
    EXPECT_EQ(inspection.outputs.back().shape, (Shape{8, 4}));
}

/** @brief Tests that a file with an average reports it and the copy of the weights it holds. */
TEST(Medium_TrainingInspection, AFileWithAnAverageReportsItAndItsBytes)
{
    HostExecutionBackend backend;
    const Config::TrainSpec spec =
        TinyRun::tiny_spec(R"(, "ema": {"decay": 0.5, "warmup_tau": 0})", K_AVERAGE_VERSION);

    SA_ASSERT_OK_AND_ASSIGN(const Apps::TrainingInspection inspection,
                            Apps::inspect_training_file("tiny.json", spec, backend));

    EXPECT_NE(inspection.average.find("exponential"), std::string::npos) << inspection.average;
    EXPECT_EQ(inspection.footprint.kept_state, 368u);
}

/** @brief Tests that a dry run reads no weights file and writes no sink. */
TEST(Medium_TrainingInspection, ADryRunReadsNoWeightsAndWritesNoSink)
{
    const SaTest::ScratchDirectory folder("sushiai_training_inspection_no_file");
    HostExecutionBackend backend;
    Config::TrainSpec spec = TinyRun::tiny_spec("");
    spec.weights = folder.path() / "never_written.sushi";
    spec.metric_sinks = SaTest::require_value(Config::parse_json(
        R"([{"type": "jsonl", "path": ")" + (folder.path() / "metrics.jsonl").generic_string()
            + R"("}])",
        "<test>"));

    SA_EXPECT_OK(Apps::inspect_training_file("tiny.json", spec, backend));

    EXPECT_FALSE(std::filesystem::exists(folder.path() / "metrics.jsonl"));
}

/** @brief Tests that the report holds the header, the output, the fusion and the memory. */
TEST(Small_TrainingInspectionPrint, TheReportHoldsTheHeaderTheFusionAndTheMemory)
{
    const std::string text = printed(printed_inspection(), std::nullopt);
    const std::string declined =
        "declined   : 1 x gemm+bias+relu: "
        + std::string(Graph::fusion_decline_reason(Graph::FusionDecline::ValueIsObserved)) + "\n";

    EXPECT_NE(text.find("sushiai inspect\n"), std::string::npos) << text;
    EXPECT_NE(text.find("Config     : tiny.json\n"), std::string::npos) << text;
    EXPECT_NE(text.find("Objective  : cross_entropy\n"), std::string::npos) << text;
    EXPECT_NE(text.find("Data       : rings (2 x 8)\n"), std::string::npos) << text;
    EXPECT_NE(text.find("Optimizer  : adamw\n"), std::string::npos) << text;
    EXPECT_NE(text.find("Precision  : fp32\n"), std::string::npos) << text;
    EXPECT_NE(text.find("Average    : none\n"), std::string::npos) << text;
    EXPECT_NE(text.find("parameters : 1 tensors, 6 scalars, 24 bytes\n"), std::string::npos)
        << text;
    EXPECT_NE(text.find("output     : logits [8, 4]\n"), std::string::npos) << text;
    EXPECT_NE(text.find("graph      : 12 nodes, 10 behind fusion\n"), std::string::npos) << text;
    EXPECT_NE(text.find("fused      : 2 x gemm+bias\n"), std::string::npos) << text;
    EXPECT_NE(text.find(declined), std::string::npos) << text;
    EXPECT_NE(text.find("  parameters        24 bytes\n"), std::string::npos) << text;
    EXPECT_NE(text.find("  buffers           0 bytes\n"), std::string::npos) << text;
    EXPECT_NE(text.find("  gradients         24 bytes\n"), std::string::npos) << text;
    EXPECT_NE(text.find("  optimizer state   48 bytes\n"), std::string::npos) << text;
    EXPECT_NE(text.find("  kept run state    0 bytes\n"), std::string::npos) << text;
    EXPECT_NE(text.find("  arena activation  2.00 KiB (2048 bytes) in 3 buffers, "
                        "4.00 KiB (4096 bytes) one by one\n"),
              std::string::npos)
        << text;
    EXPECT_NE(text.find("  total             2.09 KiB (2144 bytes)\n"), std::string::npos) << text;
    EXPECT_EQ(text.find("budget"), std::string::npos) << text;
}

/** @brief Tests that a run under its budget prints the bytes left and no remedy. */
TEST(Small_TrainingInspectionPrint, ARunUnderItsBudgetPrintsTheBytesLeft)
{
    const std::string text = printed(printed_inspection(), 4096);

    EXPECT_NE(text.find("budget     : 4.00 KiB (4096 bytes); the run holds "
                        "1.91 KiB (1952 bytes) less\n"),
              std::string::npos)
        << text;
    EXPECT_EQ(text.find("  - "), std::string::npos) << text;
}

/** @brief Tests that a run over its budget prints the excess and what the file may change. */
TEST(Small_TrainingInspectionPrint, ARunOverItsBudgetPrintsTheExcessAndItsRemedies)
{
    const std::string text = printed(printed_inspection(), 1024);

    EXPECT_NE(text.find("budget     : 1.00 KiB (1024 bytes); the run holds "
                        "1.09 KiB (1120 bytes) more\n"),
              std::string::npos)
        << text;
    EXPECT_NE(text.find("  - a smaller batch in the data block"), std::string::npos) << text;
    EXPECT_NE(text.find("  - an optimizer that keeps one buffer a parameter"), std::string::npos)
        << text;
}

/** @brief Tests that a graph whose fusion is off prints its nodes and says so. */
TEST(Small_TrainingInspectionPrint, AGraphWhoseFusionIsOffSaysSo)
{
    Apps::TrainingInspection inspection = printed_inspection();
    inspection.fusion_enabled = false;
    inspection.nodes_after = 12;

    const std::string text = printed(inspection, std::nullopt);

    EXPECT_NE(text.find("graph      : 12 nodes; fusion is off\n"), std::string::npos) << text;
    EXPECT_EQ(text.find("fused      :"), std::string::npos) << text;
}

/** @brief Tests that arenas that overlap no buffer print why. */
TEST(Small_TrainingInspectionPrint, ArenasThatOverlapNoBufferPrintWhy)
{
    Apps::TrainingInspection inspection = printed_inspection();
    inspection.reuse_note = "the graph has one buffer";

    const std::string text = printed(inspection, std::nullopt);

    EXPECT_NE(text.find("  the arenas overlap no buffer: the graph has one buffer\n"),
              std::string::npos)
        << text;
}
