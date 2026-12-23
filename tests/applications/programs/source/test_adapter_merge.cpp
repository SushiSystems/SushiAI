/**************************************************************************/
/* test_adapter_merge.cpp                                                 */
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
 * @file test_adapter_merge.cpp
 * @brief Tests the merge of an adapter file into base weights and its refusals.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_adapter_merge.md
 */

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/adapter_checkpoint.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/train/adapter_rules.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/training_graph.hpp>

#include "adapter_merge.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    constexpr std::string_view K_MODEL =
        R"({"format_version": 2, "input": {"shape": [4]},
            "layers": [{"type": "linear", "units": 3}]})";

    /** @brief Returns the training file that trains @p block, or none when empty. */
    std::string training_text(std::string_view block)
    {
        return std::string(R"({"sushiai_train": 7, "model": "model.json",
            "objective": {"type": "cross_entropy"},
            "data": {"type": "rings", "batch_size": 8, "batches": 2, "classes": 3, "seed": 1},
            "optimizer": {"type": "adamw", "learning_rate": 3e-3}, "epochs": 1)") +
               std::string(block) + "}";
    }

    /** @brief The "adapters" member the merges read. */
    constexpr std::string_view K_ADAPTERS =
        R"(, "adapters": {"type": "lora", "rank": 2, "targets": ["*"]})";

    /** @brief Provides a folder with a model, a training file, base and adapter weights. */
    class Medium_AdapterMerge : public ::testing::Test
    {
        protected:
            /** @brief Writes the files; every tensor holds distinct values. */
            void SetUp() override
            {
                std::filesystem::create_directories(folder.path());
                std::ofstream(folder.path() / "model.json") << K_MODEL;
                std::ofstream(folder.path() / "train.json") << training_text(K_ADAPTERS);
                SA_ASSERT_OK_AND_ASSIGN(registries, Apps::compose_registries());
                write_weights(false, folder.path() / "base.sushi");
                write_weights(true, folder.path() / "adapter.sushi");
            }

            /** @brief Builds the model, adapted or not, declared by one probe trace. */
            NN::ModelGraph make_model(bool adapted)
            {
                const Config::ModelSpec spec = SaTest::require_value(
                    Config::load_model(folder.path() / "model.json"));
                NN::ModelGraph model =
                    SaTest::require_value(NN::build_model(registries.nodes, spec));
                if (adapted)
                {
                    const Config::TrainSpec training = SaTest::require_value(
                        Config::load_train(folder.path() / "train.json"));
                    SA_EXPECT_OK(Train::attach_adapters(
                        model, SaTest::require_value(Train::read_adapter_plan(
                                   training.adapters, "adapters"))));
                }

                Train::GraphOptions options;
                options.dtype = spec.input_dtype;
                SA_EXPECT_OK(Train::build_probe_graph(
                                 model,
                                 SaTest::require_value(
                                     Train::batch_shape(1, spec.input_shape)),
                                 options)
                                 .status());
                return model;
            }

            /** @brief Saves the model's weights, or its adapters alone, at @p path. */
            void write_weights(bool adapted, const std::filesystem::path& path)
            {
                NN::ModelGraph model = make_model(adapted);
                NN::ModelState state =
                    SaTest::require_value(NN::ModelState::create(backend.engine(), model));
                for (const NN::StateEntry& entry : state.entries())
                {
                    std::vector<double> values;
                    for (std::int64_t i = 0; i < entry.shape.num_elements(); ++i)
                        values.push_back(0.125 * static_cast<double>(i % 5) - 0.25);
                    SA_EXPECT_OK(write_reals(
                        *SaTest::require_value(state.tensor(entry.state)), values));
                }

                SA_EXPECT_OK(adapted ? IO::save_adapter_checkpoint(path, state)
                                     : IO::save_checkpoint(path, state));
            }

            /** @brief Returns the values of the entry of @p state whose name ends @p suffix. */
            static std::vector<double> values_of(NN::ModelState& state, std::string_view suffix)
            {
                for (const NN::StateEntry& entry : state.entries())
                {
                    const std::string_view name = entry.name;
                    if (name.size() >= suffix.size() &&
                        name.substr(name.size() - suffix.size()) == suffix)
                        return SaTest::require_value(
                            read_reals(*SaTest::require_value(state.tensor(entry.state))));
                }
                ADD_FAILURE() << "no entry ends " << suffix;
                return {};
            }

            /** @brief Returns the request that merges the two files into "merged.sushi". */
            Apps::AdapterMergeRequest request() const
            {
                Apps::AdapterMergeRequest merge;
                merge.model = folder.path() / "model.json";
                merge.weights = folder.path() / "base.sushi";
                merge.adapter = folder.path() / "adapter.sushi";
                merge.training = folder.path() / "train.json";
                merge.output = folder.path() / "merged.sushi";
                return merge;
            }

            /** @brief Names the folder after the case, so two shards never share one. */
            const std::string folder_name =
                std::string("sushiai_adapter_merge_") +
                ::testing::UnitTest::GetInstance()->current_test_info()->name();

            SaTest::ScratchDirectory folder{folder_name.c_str()};
            HostExecutionBackend backend;
            Apps::Registries registries;
    };
} // namespace

/** @brief Tests that the merged weight is W + B A for alpha equal to the rank. */
TEST_F(Medium_AdapterMerge, WritesTheBaseWeightPlusTheAdapterProduct)
{
    SA_ASSERT_OK_AND_ASSIGN(const Apps::AdapterMergeReport report,
                            Apps::merge_adapter_weights(request(), registries));

    EXPECT_EQ(report.records, 2u);
    NN::ModelGraph adapted = make_model(true);
    NN::ModelState state =
        SaTest::require_value(NN::ModelState::create(backend.engine(), adapted));
    SA_EXPECT_OK(IO::load_checkpoint(folder.path() / "base.sushi", state));
    SA_EXPECT_OK(IO::load_adapter_checkpoint(folder.path() / "adapter.sushi", state));
    const std::vector<double> base = values_of(state, "weight");
    const std::vector<double> down = values_of(state, "lora_a");
    const std::vector<double> up = values_of(state, "lora_b");
    NN::ModelGraph plain = make_model(false);
    NN::ModelState merged =
        SaTest::require_value(NN::ModelState::create(backend.engine(), plain));
    SA_EXPECT_OK(IO::load_checkpoint(folder.path() / "merged.sushi", merged));
    const std::vector<double> weight = values_of(merged, "weight");

    ASSERT_EQ(weight.size(), 12u);
    for (std::size_t o = 0; o < 3; ++o)
        for (std::size_t k = 0; k < 4; ++k)
            EXPECT_NEAR(weight[o * 4 + k],
                        base[o * 4 + k] + up[o * 2] * down[k] + up[o * 2 + 1] * down[4 + k],
                        1e-6);
}

/** @brief Tests that an existing output is kept unless the request replaces it. */
TEST_F(Medium_AdapterMerge, KeepsAnExistingOutputUnlessForced)
{
    std::ofstream(folder.path() / "merged.sushi") << "kept";

    SA_EXPECT_FAILURE(Apps::merge_adapter_weights(request(), registries).status(),
                      StatusCode::InvalidDescription, "--force");
    Apps::AdapterMergeRequest forced = request();
    forced.existing = IO::ExistingFiles::Replace;
    SA_EXPECT_OK(Apps::merge_adapter_weights(forced, registries));
}

/** @brief Tests that a training file without adapters gives nothing to merge. */
TEST_F(Medium_AdapterMerge, RefusesATrainingFileWithoutAdapters)
{
    std::ofstream(folder.path() / "train.json") << training_text("");

    SA_EXPECT_FAILURE(Apps::merge_adapter_weights(request(), registries).status(),
                      StatusCode::InvalidDescription, "adapters");
}
