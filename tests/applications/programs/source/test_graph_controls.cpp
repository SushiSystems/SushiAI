/**************************************************************************/
/* test_graph_controls.cpp                                                */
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
 * @file test_graph_controls.cpp
 * @brief Tests what GraphControls reads from a training file and writes into a trace's options.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>
#include <gtest/gtest.h>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/train/steps.hpp>
#include "graph_controls.hpp"
#include "tiny_run_files.hpp"

using namespace SushiAI;
namespace TinyRun = SushiAI::Apps::TinyRunTest;

namespace
{
    /** @brief The version of a training file that may state the three keys. */
    constexpr int K_VERSION = 7;

    /** @brief Reads the controls of the tiny run's file with @p members after its epochs. */
    Result<std::unique_ptr<Apps::GraphControls>> read_controls(const std::string& members)
    {
        return Apps::GraphControls::read(TinyRun::tiny_spec(members, K_VERSION));
    }

    /** @brief Names the members of a file and the line its header prints for them. */
    struct LineRow
    {
        const char* name;    /**< Names the row in the test's name. */
        const char* members; /**< Holds the members after the epochs of the file. */
        const char* line;    /**< Holds the line the header prints. */
    };

    /** @brief Runs one file per row. */
    class Small_GraphControlsLine : public testing::TestWithParam<LineRow> {};
} // namespace

/** @brief Tests that a file without the three keys leaves a trace's options at their defaults. */
TEST(Small_GraphControls, AFileWithoutTheKeysKeepsTheDefaultOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::GraphControls> controls,
                            read_controls(""));
    Train::GraphOptions options;

    controls->apply(options);

    EXPECT_EQ(options.precision, nullptr);
    EXPECT_TRUE(options.fusion.enabled);
    EXPECT_TRUE(options.fusion.disabled.empty());
    EXPECT_TRUE(options.rematerialise);
    EXPECT_FALSE(options.loss_scaling);
}

/** @brief Tests that an fp16 file gives the trace the mixed policy and a scaled loss. */
TEST(Small_GraphControls, AnFp16FileNarrowsAndScalesTheLoss)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::GraphControls> controls,
                            read_controls(R"(, "precision": "fp16")"));
    Train::GraphOptions options;

    controls->apply(options);

    ASSERT_NE(options.precision, nullptr);
    EXPECT_EQ(options.precision->name(), "mixed");
    EXPECT_EQ(options.precision, controls->precision());
    EXPECT_TRUE(options.loss_scaling);
}

/** @brief Tests that an fp16 file that turns the scaling off narrows and scales no loss. */
TEST(Small_GraphControls, AnFp16FileThatTurnsScalingOffScalesNoLoss)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Apps::GraphControls> controls,
        read_controls(R"(, "precision": {"type": "fp16", "loss_scaling": false})"));
    Train::GraphOptions options;

    controls->apply(options);

    EXPECT_NE(options.precision, nullptr);
    EXPECT_FALSE(options.loss_scaling);
    EXPECT_FALSE(controls->loss_scaling().has_value());
}

/** @brief Tests that the options of the loss scaler are the ones the file states. */
TEST(Small_GraphControls, TheLossScaleOptionsAreTheOnesTheFileStates)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Apps::GraphControls> controls,
        read_controls(R"(, "precision": {"type": "fp16", "loss_scaling": {"initial": 1024}})"));

    ASSERT_TRUE(controls->loss_scaling().has_value());
    EXPECT_EQ(controls->loss_scaling()->initial, 1024.0);
}

/** @brief Tests that the fusion and the rematerialisation of the file reach the options. */
TEST(Small_GraphControls, TheFusionAndTheRematerialisationReachTheOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Apps::GraphControls> controls,
        read_controls(R"(, "fusion": {"disabled": ["gemm+bias+gelu"]}, "rematerialise": "off")"));
    Train::GraphOptions options;

    controls->apply(options);

    EXPECT_TRUE(options.fusion.enabled);
    ASSERT_EQ(options.fusion.disabled.size(), 1u);
    EXPECT_EQ(options.fusion.disabled[0], Graph::FusedForm::GEMMBiasGELU);
    EXPECT_FALSE(options.rematerialise);
}

/** @brief Tests that a file that scales the loss and has a cluster section is refused. */
TEST(Small_GraphControls, AFileThatScalesTheLossOverAClusterIsRefused)
{
    SA_EXPECT_FAILURE(read_controls(R"(, "precision": "fp16", "cluster": {})"),
                      StatusCode::Unsupported, "scales the loss", "'cluster'",
                      "\"loss_scaling\": false");
}

/** @brief Tests that a cluster file that narrows and turns the scaling off is read. */
TEST(Small_GraphControls, AClusterFileThatTurnsScalingOffIsRead)
{
    SA_EXPECT_OK(read_controls(
        R"(, "precision": {"type": "fp16", "loss_scaling": false}, "cluster": {})"));
}

/** @brief Tests that a refusal of a section reader is the refusal of the controls. */
TEST(Small_GraphControls, ARefusedSectionRefusesTheControls)
{
    SA_EXPECT_FAILURE(read_controls(R"(, "rematerialise": "checkpoint")"),
                      StatusCode::InvalidDescription, "rematerialise", "'checkpoint'");
}

/** @brief Tests that the header line names the precision and the scale the first step runs at. */
TEST_P(Small_GraphControlsLine, TheLineNamesThePrecisionAndTheFirstScale)
{
    const LineRow& row = GetParam();
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::GraphControls> controls,
                            read_controls(row.members));

    EXPECT_EQ(controls->describe(), row.line);
}

INSTANTIATE_TEST_SUITE_P(
    Files, Small_GraphControlsLine,
    testing::Values(
        LineRow{"NoKey", "", "fp32"},
        LineRow{"Fp16", R"(, "precision": "fp16")", "fp16, loss scale from 65536"},
        LineRow{"Fp16WithoutScaling",
                R"(, "precision": {"type": "fp16", "loss_scaling": false})", "fp16"},
        LineRow{"Fp16AtTheLargestScale",
                R"(, "precision": {"type": "fp16", "loss_scaling": {"initial": 1073741824}})",
                "fp16, loss scale from 1073741824"},
        LineRow{"Fp32WithScaling", R"(, "precision": {"type": "fp32", "loss_scaling": true})",
                "fp32, loss scale from 65536"}),
    [](const testing::TestParamInfo<LineRow>& info) { return std::string(info.param.name); });
