/**************************************************************************/
/* test_inference_preparation.cpp                                         */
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
 * @file test_inference_preparation.cpp
 * @brief Tests that prepare_inference() honours its two hooks and the weight file it names.
 * @author Mustafa Garip
 */

#include "inference_preparation.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/scratch_files/scratch_file.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/adapter_rules.hpp>

#include "prepared_inference_harness.hpp"
#include "registries.hpp"
#include "role_hidden_dataset.hpp"
#include "tiny_yolo_files.hpp"

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace Prepared = SushiAI::Apps::PreparedTest;
namespace TinyYolo = SushiAI::Apps::TinyYoloTest;

namespace
{
    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_InferencePreparation : public SaTest::EngineTest {};

    /** @brief Holds the files of the tiny_yolo fixture a request is made from. */
    struct FixtureFiles
    {
        /** @brief The model file of the fixture. */
        std::filesystem::path model_path = TinyYolo::fixture_directory() / "model.json";

        /** @brief A weight file no file stands behind. */
        std::filesystem::path weights_path = "absent_weights.sushi";

        /** @brief The parsed model file. */
        Config::ModelSpec model;

        /** @brief The data section of the fixture. */
        Config::DataSpec data;

        /** @brief The registries the build reads. */
        Apps::Registries registries;
    };

    /** @brief Reads the fixture files, or stops with the refusal. */
    FixtureFiles read_fixture_files()
    {
        FixtureFiles files;
        files.model = SaTest::require_value(Config::load_model(files.model_path));
        files.data = SaTest::require_value(Prepared::fixture_data_spec());
        files.registries = SaTest::require_value(Apps::compose_registries());
        return files;
    }

    /** @brief Attaches a low-rank pair of rank 2 to every layer of @p model. */
    Status attach_low_rank_pairs(NN::ModelGraph& model)
    {
        SA_TRY_ASSIGN(const Config::Value block,
                      Config::parse_json(R"({"type": "lora", "rank": 2, "targets": ["*"]})",
                                         "<test>"));
        SA_TRY_ASSIGN(const Train::AdapterPlan plan, Train::read_adapter_plan(block, "adapters"));
        return Train::attach_adapters(model, plan);
    }

    /** @brief Copies the values of every entry of @p state, in order, into @p values. */
    Status read_state_into(NN::ModelState& state, std::vector<double>& values)
    {
        for (const NN::StateEntry& entry : state.entries())
        {
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor, state.tensor(entry.state));
            const std::vector<double> read = SaTest::read_tensor(*tensor);
            values.insert(values.end(), read.begin(), read.end());
        }

        return Status();
    }

    /** @brief Returns the fixture files with a model that lists a normalisation of its own. */
    FixtureFiles read_normalised_files()
    {
        FixtureFiles files = read_fixture_files();
        const Config::Value root = SaTest::require_value(Config::parse_json(R"({
            "format_version": 2,
            "input": { "shape": [16, 16, 3] },
            "layers": [
                { "type": "conv2d", "filters": 8, "kernel": 3, "stride": 2, "padding": 1,
                  "use_bias": false },
                { "type": "batchnorm2d", "bn_epsilon": 0.5 },
                { "type": "conv2d", "filters": 14, "kernel": 1, "stride": 1, "padding": 0,
                  "use_bias": true }
            ],
            "outputs": [ { "node": 2, "port": "output", "name": "head.0" } ],
            "task": {
                "type": "anchor_detection",
                "classes": 2,
                "anchors": [[0.25, 0.25], [0.5, 0.5]],
                "heads": [
                    { "output": "head.0", "anchors": [0, 1], "coding": "logit", "scale_xy": 1.0 }
                ],
                "suppression": { "criterion": "iou" }
            }
        })", "<test>"));
        files.model = SaTest::require_value(Config::parse_model(root, "<test>"));
        return files;
    }

    /** @brief Holds the values a state was drawn with and the ones the report reads. */
    struct StateValues
    {
        std::vector<double> drawn; /**< The values before the build folded anything. */
        std::vector<double> held;  /**< The values once the build is finished. */
    };

    /** @brief Builds @p request over a drawn state and reads the state twice into @p values. */
    void read_state_twice(const Apps::Registries& registries, ExecutionBackend& backend,
                          Apps::InferenceRequest& request, StateValues& values)
    {
        NN::ModelState* built = nullptr;
        request.hooks.fill_state = [](ExecutionBackend& filled, NN::ModelState& state)
        {
            return NN::initialize(filled, state);
        };
        request.hooks.check_state = [&](NN::ModelGraph&, NN::ModelState& state)
        {
            built = &state;
            return read_state_into(state, values.drawn);
        };
        const auto build = Apps::prepare_inference(registries, backend, request);
        ASSERT_TRUE(build.has_value()) << build.status().message();
        ASSERT_NE(built, nullptr);
        SA_EXPECT_OK(read_state_into(*built, values.held));
    }

    /** @brief Returns a hook that copies the values of every adapter entry into @p values. */
    std::function<Status(NN::ModelGraph&, NN::ModelState&)> read_adapters_into(
        std::vector<double>& values)
    {
        return [&values](NN::ModelGraph&, NN::ModelState& state) -> Status
        {
            for (const NN::StateEntry& entry : state.entries())
            {
                if (!entry.adapter)
                    continue;
                SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor, state.tensor(entry.state));
                const std::vector<double> read = SaTest::read_tensor(*tensor);
                values.insert(values.end(), read.begin(), read.end());
            }

            return Status();
        };
    }
} // namespace

/** @brief Tests that a state left to prepare_inference() is loaded from the weight file. */
TEST_F(Medium_InferencePreparation, AWeightFileThatDoesNotExistRefusesTheBuild)
{
    const FixtureFiles files = read_fixture_files();
    const Apps::InferenceRequest request{files.model_path, files.weights_path, files.model,
                                         files.data};

    const auto build = Apps::prepare_inference(files.registries, backend(), request);

    EXPECT_FALSE(build.has_value());
}

/** @brief Tests that the fill hook runs once and takes the place of the weight load. */
TEST_F(Medium_InferencePreparation, TheFillHookRunsOnceInPlaceOfTheWeightLoad)
{
    const FixtureFiles files = read_fixture_files();
    int calls = 0;
    Apps::InferenceRequest request{files.model_path, files.weights_path, files.model, files.data};
    request.hooks.fill_state = [&calls](ExecutionBackend& filled, NN::ModelState& state)
    {
        ++calls;
        return NN::initialize(filled, state);
    };

    const auto build = Apps::prepare_inference(files.registries, backend(), request);

    ASSERT_TRUE(build.has_value()) << build.status().message();
    EXPECT_EQ(calls, 1);
}

/** @brief Tests that adapter entries a weight file leaves out hold the values they declare. */
TEST_F(Medium_InferencePreparation, AnAdapterTheWeightFileLeavesOutStartsAsDeclared)
{
    const SaTest::ScratchFile plain("sushiai_inference_preparation_plain.sushi");
    const std::filesystem::path weights = plain.path();
    const FixtureFiles files = read_fixture_files();
    Apps::InferenceRequest saving{files.model_path, weights, files.model, files.data};
    saving.hooks.fill_state = [](ExecutionBackend& filled, NN::ModelState& state)
    {
        return NN::initialize(filled, state);
    };
    saving.hooks.check_state = [&weights](NN::ModelGraph&, NN::ModelState& state)
    {
        return IO::save_checkpoint(weights, state);
    };
    SA_EXPECT_OK(Apps::prepare_inference(files.registries, backend(), saving));
    std::vector<double> declared;
    Apps::InferenceRequest drawing = saving;
    drawing.hooks.prepare_model = attach_low_rank_pairs;
    drawing.hooks.check_state = read_adapters_into(declared);
    SA_EXPECT_OK(Apps::prepare_inference(files.registries, backend(), drawing));
    std::vector<double> loaded;
    Apps::InferenceRequest loading{files.model_path, weights, files.model, files.data};
    loading.hooks.prepare_model = attach_low_rank_pairs;
    loading.hooks.check_state = read_adapters_into(loaded);

    SA_EXPECT_OK(Apps::prepare_inference(files.registries, backend(), loading));

    EXPECT_FALSE(declared.empty());
    EXPECT_EQ(loaded, declared);
}

/** @brief Tests that the dataset of the build is the one the wrap hook returned. */
TEST_F(Medium_InferencePreparation, TheWrapHookServesTheDatasetItReturns)
{
    const FixtureFiles files = read_fixture_files();
    Apps::InferenceRequest request{files.model_path, files.weights_path, files.model, files.data};
    request.hooks.fill_state = [](ExecutionBackend& filled, NN::ModelState& state)
    {
        return NN::initialize(filled, state);
    };
    request.hooks.wrap_dataset = [](std::unique_ptr<Data::Dataset> read)
    {
        return std::make_unique<Prepared::RoleHiddenDataset>(std::move(read), Data::K_ROLE_FIT);
    };

    const auto build = Apps::prepare_inference(files.registries, backend(), request);

    ASSERT_TRUE(build.has_value()) << build.status().message();
    EXPECT_TRUE(Data::find_target(build.value()->prepared().dataset.targets(), Data::K_ROLE_FIT)
                == nullptr);
}

/** @brief Tests that the report runs over a state its normalisations are folded into. */
TEST_F(Medium_InferencePreparation, AReportWithoutViewsReadsAFoldedState)
{
    const FixtureFiles files = read_normalised_files();
    Apps::InferenceRequest request{files.model_path, files.weights_path, files.model, files.data};
    StateValues values;

    read_state_twice(files.registries, backend(), request, values);

    EXPECT_FALSE(values.drawn.empty());
    EXPECT_NE(values.held, values.drawn);
}

/** @brief Tests that a request with views keeps the state each view's own graph reads. */
TEST_F(Medium_InferencePreparation, AReportWithViewsReadsTheStateAsItWasLoaded)
{
    const FixtureFiles files = read_normalised_files();
    Apps::InferenceRequest request{files.model_path, files.weights_path, files.model, files.data};
    request.views = Apps::AugmentedViews{{1.0f}};
    StateValues values;

    read_state_twice(files.registries, backend(), request, values);

    EXPECT_FALSE(values.drawn.empty());
    EXPECT_EQ(values.held, values.drawn);
}
