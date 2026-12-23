/**************************************************************************/
/* test_quantization_setup.cpp                                            */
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
 * @file test_quantization_setup.cpp
 * @brief Tests quantisation-aware training from a float classifier to exported weights.
 * @author Mustafa Garip
 */

#include <cmath>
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
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/steps.hpp>

#include "adapter_merge.hpp"
#include "quantization_setup.hpp"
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

    /** @brief The data every run reads. */
    constexpr std::string_view K_DATA =
        R"("data": {"type": "rings", "batch_size": 32, "batches": 8, "classes": 4,
                    "distractors": 0, "seed": 5})";

    /** @brief Writes @p text to @p path. */
    void write_text(const std::filesystem::path& path, const std::string& text)
    {
        std::ofstream(path) << text;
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

    /**
     * @brief Returns the share of the data's rows the quantised model of @p training, with the
     *        weights @p weights, classifies right.
     */
    double quantised_accuracy(const Apps::Registries& registries, ExecutionBackend& backend,
                              const std::filesystem::path& folder,
                              const std::filesystem::path& weights,
                              const std::filesystem::path& training)
    {
        const Config::TrainSpec spec = SaTest::require_value(Config::load_train(training));
        const Config::ModelSpec model_spec =
            SaTest::require_value(Config::load_model(folder / "model.json"));
        NN::ModelGraph model =
            SaTest::require_value(NN::build_model(registries.nodes, model_spec));
        SA_EXPECT_OK(Apps::attach_stated_quantization(model, spec));
        SA_EXPECT_OK(Train::declare_parameters(model, model_spec.input_shape,
                                               model_spec.input_dtype));
        NN::ModelState state =
            SaTest::require_value(NN::ModelState::create(backend.engine(), model));
        SA_EXPECT_OK(IO::load_checkpoint(weights, state));
        const Train::TracedStep traced =
            SaTest::require_value(Train::build_evaluation_graph(model, Shape{32, 2}));
        Graph::TensorPool pool(backend.engine());
        const std::unique_ptr<Train::EvaluationStep> step = SaTest::require_value(
            Train::EvaluationStep::make(backend, traced, state, pool));
        const std::unique_ptr<Data::Dataset> rows = SaTest::require_value(Data::make_dataset(
            registries.datasets, backend.engine(), spec.data.type, spec.data.attributes,
            "data"));

        Data::Batch batch;
        std::size_t right = 0;
        for (std::size_t b = 0; b < rows->batch_count(); ++b)
        {
            SA_EXPECT_OK(rows->read(b, batch));
            SA_EXPECT_OK(step->run_batch(batch));
            const std::vector<double> logits = SaTest::read_tensor(
                *SaTest::require_value(step->output(traced.outputs.all().front().first)));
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

    /** @brief Trains the float classifier the quantised runs start from. */
    void train_float(const std::filesystem::path& folder, ExecutionBackend& backend)
    {
        write_text(folder / "model.json", std::string(K_MODEL));
        write_text(folder / "train.json",
                   std::string(R"({"sushiai_train": 7, "model": "model.json",
                       "objective": {"type": "cross_entropy"}, "checkpoint": "float.sushi",
                       "optimizer": {"type": "adamw", "learning_rate": 2e-2}, "epochs": 30, )") +
                       std::string(K_DATA) + "}");
        train(folder / "train.json", backend);
    }

    class Medium_QuantizationSetup : public ::testing::TestWithParam<int>
    {

    };
} // namespace

/**
 * @brief Tests that quantisation-aware training of a float classifier converges and that the
 *        exported weights sit on the grid its scales state.
 */
TEST_P(Medium_QuantizationSetup, AQuantisedClassifierConvergesAndExportsItsGrid)
{
    const std::string bits = std::to_string(GetParam());
    const SaTest::ScratchDirectory folder(("quantization_setup_" + bits).c_str());
    std::filesystem::create_directories(folder.path());
    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
    train_float(folder.path(), backend);
    write_text(folder.path() / "quantised.json",
               std::string(R"({"sushiai_train": 7, "model": "model.json",
                   "objective": {"type": "cross_entropy"}, "weights": "float.sushi",
                   "checkpoint": "quantised.sushi",
                   "quantization": {"weight_bits": )") + bits + R"(, "activation_bits": )" +
                   bits + R"(, "symmetric_activations": false, "learn_scale": true},
                   "optimizer": {"type": "adamw", "learning_rate": 5e-3}, "epochs": 15, )" +
                   std::string(K_DATA) + "}");

    train(folder.path() / "quantised.json", backend);
    Apps::AdapterMergeRequest request;
    request.model = folder.path() / "model.json";
    request.weights = folder.path() / "quantised.sushi";
    request.training = folder.path() / "quantised.json";
    request.output = folder.path() / "exported.sushi";
    SA_EXPECT_OK(Apps::merge_adapter_weights(request, registries));

    const double accuracy =
        quantised_accuracy(registries, backend, folder.path(),
                           folder.path() / "quantised.sushi",
                           folder.path() / "quantised.json");
    EXPECT_GE(accuracy, GetParam() == 8 ? 0.9 : 0.8);

    const Config::ModelSpec model_spec =
        SaTest::require_value(Config::load_model(folder.path() / "model.json"));
    NN::ModelGraph plain =
        SaTest::require_value(NN::build_model(registries.nodes, model_spec));
    NN::ModelGraph quantised =
        SaTest::require_value(NN::build_model(registries.nodes, model_spec));
    const Config::TrainSpec spec =
        SaTest::require_value(Config::load_train(folder.path() / "quantised.json"));
    SA_EXPECT_OK(Apps::attach_stated_quantization(quantised, spec));
    SA_EXPECT_OK(Train::declare_parameters(plain, model_spec.input_shape,
                                           model_spec.input_dtype));
    SA_EXPECT_OK(Train::declare_parameters(quantised, model_spec.input_shape,
                                           model_spec.input_dtype));
    NN::ModelState exported =
        SaTest::require_value(NN::ModelState::create(backend.engine(), plain));
    NN::ModelState scales =
        SaTest::require_value(NN::ModelState::create(backend.engine(), quantised));
    SA_EXPECT_OK(IO::load_checkpoint(request.output, exported));
    SA_EXPECT_OK(IO::load_checkpoint(folder.path() / "quantised.sushi", scales));

    const std::vector<double> weight =
        SaTest::read_tensor(*SaTest::require_value(exported.tensor("0.weight")));
    const std::vector<double> steps =
        SaTest::read_tensor(*SaTest::require_value(scales.tensor("0.weight_scale")));
    ASSERT_EQ(steps.size(), 32u);
    for (std::size_t i = 0; i < weight.size(); ++i)
    {
        const double level = weight[i] / std::abs(steps[i / 2]);
        EXPECT_NEAR(level, std::nearbyint(level), 1e-3) << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Bits, Medium_QuantizationSetup, ::testing::Values(4, 8));
