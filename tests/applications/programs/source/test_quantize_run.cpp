/**************************************************************************/
/* test_quantize_run.cpp                                                  */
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
 * @file test_quantize_run.cpp
 * @brief Tests `sushiai quantize` and the inference run that rounds its weights and activations.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/evaluation_step.hpp>

#include "inference_preparation.hpp"
#include "quantization_setup.hpp"
#include "quantize_run.hpp"
#include "training_program.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief A classifier of the four rings with two hidden rows of 32. */
    constexpr std::string_view K_MODEL =
        R"({"format_version": 2, "input": {"shape": [2]},
            "layers": [{"type": "linear", "units": 32}, {"type": "relu"},
                       {"type": "linear", "units": 32}, {"type": "relu"},
                       {"type": "linear", "units": 4}]})";

    /** @brief The training file of the float run, without its closing brace. */
    constexpr std::string_view K_TRAINING =
        R"({"sushiai_train": 7, "model": "model.json",
            "objective": {"type": "cross_entropy"}, "checkpoint": "float.sushi",
            "data": {"type": "rings", "batch_size": 32, "batches": 8, "classes": 4,
                     "distractors": 0, "seed": 5},
            "optimizer": {"type": "adamw", "learning_rate": 2e-2}, "epochs": 30)";

    /** @brief Writes the model and the training file into @p folder and trains the float run. */
    void train_float(const std::filesystem::path& folder, ExecutionBackend& backend)
    {
        std::filesystem::create_directories(folder);
        std::ofstream(folder / "model.json") << K_MODEL;
        std::ofstream(folder / "float.json") << K_TRAINING << "}";
        std::ofstream(folder / "quantize.json") << K_TRAINING << R"(, "quantization": {}})";

        const Config::TrainSpec spec =
            SaTest::require_value(Config::load_train(folder / "float.json"));
        testing::internal::CaptureStdout();
        const Result<Apps::TrainingOutcome> outcome =
            Apps::run_training_file("<test>", spec, backend);
        testing::internal::GetCapturedStdout();
        SA_EXPECT_OK(outcome);
    }

    /** @brief Returns how many of the @p logits rows rank the label of @p batch first. */
    std::size_t right_rows(const std::vector<double>& logits, const Data::Batch& batch)
    {
        const std::int32_t* const labels =
            Data::find_target(batch.targets, "labels")->values.data_as<std::int32_t>();
        std::size_t right = 0;
        for (std::size_t row = 0; row < 32; ++row)
        {
            std::size_t best = 0;
            for (std::size_t c = 1; c < 4; ++c)
                best = logits[row * 4 + c] > logits[row * 4 + best] ? c : best;
            right += static_cast<std::int32_t>(best) == labels[row] ? 1 : 0;
        }

        return right;
    }

    /** @brief Builds the inference of @p weights over the data of the run, with @p hooks. */
    Result<std::unique_ptr<Apps::InferenceBuild>> build_inference(
        const std::filesystem::path& folder, const std::filesystem::path& weights,
        const Config::ModelSpec& model, const Config::TrainSpec& spec,
        const Apps::Registries& registries, ExecutionBackend& backend,
        const Apps::InferenceHooks& hooks)
    {
        const std::filesystem::path model_path = folder / "model.json";
        const Apps::InferenceRequest request{model_path, weights, model, spec.data, {},
                                             Apps::Comparison::WithTruth, hooks};
        return Apps::prepare_inference(registries, backend, request);
    }

    /** @brief Returns the share of the data's rows the prepared inference classifies right. */
    double accuracy(Apps::PreparedInference& prepared)
    {
        Data::Batch batch;
        std::size_t right = 0;
        const std::size_t batches = prepared.dataset.batch_count();
        for (std::size_t b = 0; b < batches; ++b)
        {
            SA_EXPECT_OK(prepared.dataset.read(b, batch));
            SA_EXPECT_OK(prepared.step.run_batch(batch));
            const SushiBLAS::Tensor* const output = SaTest::require_value(
                prepared.step.output(prepared.outputs.front().first));
            right += right_rows(SaTest::read_tensor(*output), batch);
        }

        return static_cast<double>(right) / static_cast<double>(batches * 32);
    }

    /** @brief Reads @p words as the command line of `sushiai quantize`. */
    Result<Apps::QuantizeRequest> request_of(const std::vector<std::string_view>& words)
    {
        return Apps::read_quantize_request(
            SushiRuntime::span<const std::string_view>(words.data(), words.size()));
    }
} // namespace

/** @brief Tests that the command line states the files and the replacement. */
TEST(Small_QuantizeRun, ReadsTheCommandLine)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const Apps::QuantizeRequest request,
        request_of({"m.json", "w.sushi", "--training", "t.json", "--output", "q.sushi",
                    "--force"}));

    EXPECT_EQ(request.model, "m.json");
    EXPECT_EQ(request.weights, "w.sushi");
    EXPECT_EQ(request.training, "t.json");
    EXPECT_EQ(request.output, "q.sushi");
    EXPECT_EQ(request.existing, IO::ExistingFiles::Replace);
}

/** @brief Tests that a missing file or value and an unknown flag are refused. */
TEST(Small_QuantizeRun, RefusesACommandLineItCannotRead)
{
    SA_EXPECT_FAILURE(request_of({"m.json", "--training", "t.json", "--output", "q.sushi"}),
                      StatusCode::InvalidDescription, "usage");
    SA_EXPECT_FAILURE(request_of({"m.json", "w.sushi", "--output", "q.sushi"}),
                      StatusCode::InvalidDescription, "usage");
    SA_EXPECT_FAILURE(request_of({"m.json", "w.sushi", "--training"}),
                      StatusCode::InvalidDescription, "names no value");
    SA_EXPECT_FAILURE(request_of({"m.json", "w.sushi", "--bits", "4"}),
                      StatusCode::InvalidDescription, "no flag");
}

/** @brief Tests that 8-bit grids fitted without training keep the float run's accuracy. */
TEST(Medium_QuantizeRun, AQuantisedFloatClassifierKeepsItsAccuracy)
{
    const SaTest::ScratchDirectory folder("quantize_run");
    HostExecutionBackend backend;
    train_float(folder.path(), backend);
    SA_ASSERT_OK_AND_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
    Apps::QuantizeRequest request;
    request.model = folder.path() / "model.json";
    request.weights = folder.path() / "float.sushi";
    request.training = folder.path() / "quantize.json";
    request.output = folder.path() / "quantised.sushi";

    SA_ASSERT_OK_AND_ASSIGN(const Apps::QuantizeReport report,
                            Apps::quantize_model(request, registries, backend));

    EXPECT_EQ(report.scales.layers, 3u);
    EXPECT_EQ(report.scales.batches, 8u);
    const Config::ModelSpec model =
        SaTest::require_value(Config::load_model(request.model));
    const Config::TrainSpec spec =
        SaTest::require_value(Config::load_train(request.training));
    SA_ASSERT_OK_AND_ASSIGN(const Apps::InferenceHooks hooks,
                            Apps::quantized_inference_hooks(request.training));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::InferenceBuild> whole,
                            build_inference(folder.path(), request.weights, model, spec,
                                            registries, backend, {}));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::InferenceBuild> rounded,
                            build_inference(folder.path(), report.output, model, spec,
                                            registries, backend, hooks));
    const double original = accuracy(whole->prepared());
    EXPECT_GE(original, 0.9);
    EXPECT_GE(accuracy(rounded->prepared()), original - 0.02);
}

/** @brief Tests that a quantised inference refuses weights no calibration has fitted. */
TEST(Medium_QuantizeRun, InferenceRefusesWeightsWithoutFittedScales)
{
    const SaTest::ScratchDirectory folder("quantize_unfitted");
    HostExecutionBackend backend;
    train_float(folder.path(), backend);
    SA_ASSERT_OK_AND_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
    const Config::ModelSpec model =
        SaTest::require_value(Config::load_model(folder.path() / "model.json"));
    const Config::TrainSpec spec =
        SaTest::require_value(Config::load_train(folder.path() / "quantize.json"));
    SA_ASSERT_OK_AND_ASSIGN(const Apps::InferenceHooks hooks,
                            Apps::quantized_inference_hooks(folder.path() / "quantize.json"));

    SA_EXPECT_FAILURE(build_inference(folder.path(), folder.path() / "float.sushi", model, spec,
                                      registries, backend, hooks),
                      StatusCode::InvalidDescription, "no fitted");
}
