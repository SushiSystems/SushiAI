/**************************************************************************/
/* test_pruning_run.cpp                                                   */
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
 * @file test_pruning_run.cpp
 * @brief Tests `sushiai prune` from the command line to a distilled, smaller classifier.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include "pruning_run.hpp"
#include "teacher_build.hpp"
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

    /** @brief The data both runs read. */
    constexpr std::string_view K_DATA =
        R"("data": {"type": "rings", "batch_size": 32, "batches": 8, "classes": 4,
                    "distractors": 0, "seed": 5},
           "optimizer": {"type": "adamw", "learning_rate": 2e-2}, "epochs": 30)";

    /** @brief Returns the training file of the original, with @p members at its end. */
    std::string original_text(std::string_view members)
    {
        return std::string(R"({"sushiai_train": 7, "model": "model.json",
                   "objective": {"type": "cross_entropy"}, "checkpoint": "original.sushi", )") +
               std::string(K_DATA) + std::string(members) + "}";
    }

    /** @brief Writes @p text to @p path. */
    void write_text(const std::filesystem::path& path, const std::string& text)
    {
        std::ofstream(path) << text;
    }

    /** @brief Returns every byte of the file at @p path. */
    std::string read_bytes(const std::filesystem::path& path)
    {
        std::ifstream in(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }

    /** @brief Trains the file @p path on @p backend. */
    void train(const std::filesystem::path& path, ExecutionBackend& backend)
    {
        const Config::TrainSpec spec = SaTest::require_value(Config::load_train(path));
        testing::internal::CaptureStdout();
        const Result<Apps::TrainingOutcome> outcome =
            Apps::run_training_file("<test>", spec, backend);
        testing::internal::GetCapturedStdout();
        SA_EXPECT_OK(outcome);
    }

    /** @brief Returns the share of the file's rows the model at @p model classifies right. */
    double accuracy(const Apps::Registries& registries, ExecutionBackend& backend,
                    const std::filesystem::path& model, const std::filesystem::path& weights,
                    const Config::TrainSpec& data)
    {
        Config::TeacherSpec spec;
        spec.model = model;
        spec.weights = weights;
        spec.roles = {{"teacher_logits", ""}};
        const std::shared_ptr<Train::Teacher> classifier = SaTest::require_value(
            Apps::make_frozen_teacher(registries, spec, backend, Shape{32, 2}));
        const std::unique_ptr<Data::Dataset> rows = SaTest::require_value(
            Data::make_dataset(registries.datasets, backend.engine(), data.data.type,
                               data.data.attributes, "data"));

        std::vector<Data::BatchTarget> outputs(1);
        outputs[0].role = "teacher_logits";
        outputs[0].values = SaTest::require_value(allocate_tensor(
            backend.engine(), Shape{32, 4}, DType::Float32, TensorAccess::Host));
        Data::Batch batch;
        std::size_t right = 0;
        for (std::size_t b = 0; b < rows->batch_count(); ++b)
        {
            SA_EXPECT_OK(rows->read(b, batch));
            SA_EXPECT_OK(classifier->fill(batch.inputs, outputs));
            const std::vector<double> logits = SaTest::read_tensor(outputs[0].values);
            const std::int32_t* const labels =
                Data::find_target(batch.targets, "labels")->values.data_as<std::int32_t>();
            for (std::size_t row = 0; row < 32; ++row)
            {
                std::size_t best = 0;
                for (std::size_t c = 1; c < 4; ++c)
                    best = logits[row * 4 + c] > logits[row * 4 + best] ? c : best;
                right += static_cast<std::int32_t>(best) == labels[row] ? 1 : 0;
            }
        }

        return static_cast<double>(right) / static_cast<double>(rows->batch_count() * 32);
    }

    /** @brief Reads @p words as the command line of `sushiai prune`. */
    Result<Apps::PruneRequest> request_of(const std::vector<std::string_view>& words)
    {
        return Apps::read_prune_request(
            SushiRuntime::span<const std::string_view>(words.data(), words.size()));
    }
} // namespace

/** @brief Tests that the command line states the files, the share and the schedule. */
TEST(Small_PruningRun, ReadsTheCommandLine)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const Apps::PruneRequest request,
        request_of({"m.json", "w.sushi", "--sparsity", "0.5", "--output", "out", "--stage", "2",
                    "--stages", "3", "--force"}));

    EXPECT_EQ(request.weights, "w.sushi");
    EXPECT_DOUBLE_EQ(request.sparsity, 0.5);
    EXPECT_EQ(request.stage, 2);
    EXPECT_EQ(request.stages, 3);
    EXPECT_EQ(request.existing, IO::ExistingFiles::Replace);
}

/** @brief Tests that a command line missing a file or a share is refused. */
TEST(Small_PruningRun, RefusesAnIncompleteCommandLine)
{
    SA_EXPECT_FAILURE(request_of({"m.json", "--sparsity", "0.5", "--output", "out"}),
                      StatusCode::InvalidDescription, "usage");
    SA_EXPECT_FAILURE(request_of({"m.json", "w.sushi", "--output", "out"}),
                      StatusCode::InvalidDescription, "usage");
    SA_EXPECT_FAILURE(request_of({"m.json", "w.sushi", "--sparsity"}),
                      StatusCode::InvalidDescription, "names no value");
}

/** @brief Tests that half the channels go and distillation recovers the accuracy. */
TEST(Medium_PruningRun, APrunedClassifierRecoversUnderDistillation)
{
    const SaTest::ScratchDirectory folder("pruning_run");
    std::filesystem::create_directories(folder.path());
    write_text(folder.path() / "model.json", std::string(K_MODEL));
    write_text(folder.path() / "train.json", original_text(""));
    write_text(folder.path() / "distill.json",
               std::string(R"({"sushiai_train": 7, "model": "pruned/model.json",
                   "weights": "pruned/weights.sushi", "objective": {"type": "distillation"},
                   "teacher": {"model": "model.json", "weights": "original.sushi"},
                   "checkpoint": "distilled.sushi", )") +
                   std::string(K_DATA) + "}");
    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
    train(folder.path() / "train.json", backend);

    Apps::PruneRequest request;
    request.model = folder.path() / "model.json";
    request.weights = folder.path() / "original.sushi";
    request.output = folder.path() / "pruned";
    request.training = folder.path() / "train.json";
    request.sparsity = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const Apps::PruneReport report,
                            Apps::prune_model(request, registries, backend));
    train(folder.path() / "distill.json", backend);

    ASSERT_EQ(report.rows.size(), 2u);
    EXPECT_EQ(report.rows[0].after, 16);
    EXPECT_EQ(report.rows[1].after, 16);
    const Config::TrainSpec data =
        SaTest::require_value(Config::load_train(folder.path() / "train.json"));
    const double original = accuracy(registries, backend, request.model, request.weights, data);
    const double distilled = accuracy(registries, backend, report.model,
                                      folder.path() / "distilled.sushi", data);
    EXPECT_GE(original, 0.9);
    EXPECT_GE(distilled, original - 0.05);
}

/** @brief Tests that how a file trains, beside its data and its loss, changes no Taylor ranking. */
TEST(Medium_PruningRun, TheSettingsOfATrainingRunLeaveTheTaylorRankingAsItIs)
{
    const SaTest::ScratchDirectory folder("pruning_settings");
    std::filesystem::create_directories(folder.path());
    write_text(folder.path() / "model.json", std::string(K_MODEL));
    write_text(folder.path() / "train.json", original_text(""));
    write_text(folder.path() / "settings.json",
               original_text(R"(, "quantization": {}, "precision": "fp16", "freeze": ["0.*"],
                   "adapters": {"type": "lora", "rank": 2, "targets": ["*"]})"));
    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
    train(folder.path() / "train.json", backend);
    Apps::PruneRequest plain;
    plain.model = folder.path() / "model.json";
    plain.weights = folder.path() / "original.sushi";
    plain.output = folder.path() / "plain";
    plain.training = folder.path() / "train.json";
    plain.sparsity = 0.5;
    Apps::PruneRequest stated = plain;
    stated.output = folder.path() / "stated";
    stated.training = folder.path() / "settings.json";

    SA_ASSERT_OK_AND_ASSIGN(const Apps::PruneReport expected,
                            Apps::prune_model(plain, registries, backend));
    SA_ASSERT_OK_AND_ASSIGN(const Apps::PruneReport report,
                            Apps::prune_model(stated, registries, backend));

    EXPECT_EQ(read_bytes(report.weights), read_bytes(expected.weights));
}
