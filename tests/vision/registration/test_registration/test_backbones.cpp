/**************************************************************************/
/* test_backbones.cpp                                                     */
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
 * @file test_backbones.cpp
 * @brief Tests that the ViT-Tiny and ConvNeXt-Tiny model files build and overfit one batch.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/host_table.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/optim/adamw.hpp>
#include <SushiAI/seeded_noise/host_noise.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/train/training_step.hpp>

#include "registration_test_support.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Names one backbone file, the input it is tested at and its parameter count. */
    struct Backbone
    {
        const char* name;        /**< The suffix of the case. */
        const char* folder;      /**< The folder under applications/examples. */
        std::int64_t side;       /**< Height and width of the overfit batch, in pixels. */
        std::int64_t parameters; /**< Parameters of the file at 1000 classes. */
    };

    /**
     * @brief Holds the two files. ConvNeXt-T's count is the published 28589128; ViT-Tiny's is
     *        DeiT-Ti's 5717416 without the 37824 positions and 192 class token, plus the 4608
     *        LayerScale gains.
     */
    const std::vector<Backbone> K_BACKBONES = {
        {"ViTTiny", "vit_tiny", 64, 5684008},
        {"ConvNeXtTiny", "convnext_tiny", 32, 28589128},
    };

    /** @brief Holds the images of the overfit batch, the classes and the updates. */
    constexpr std::int64_t K_BATCH = 2;
    constexpr std::int64_t K_CLASSES = 1000;
    constexpr int K_UPDATES = 100;

    /** @brief Loads the model file of @p backbone at its file input. */
    Config::ModelSpec load_spec(const Backbone& backbone)
    {
        const std::filesystem::path path = std::filesystem::path(SA_REPOSITORY_ROOT) /
                                           "applications" / "examples" / backbone.folder /
                                           "model.json";

        return SaTest::require_value(Config::load_model(path));
    }

    /** @brief Builds @p spec over the layers and the vision nodes. */
    NN::ModelGraph build(const Config::ModelSpec& spec)
    {
        const NN::NodeRegistry registry = SaTest::require_value(SaTest::composed());

        return SaTest::require_value(NN::build_model(registry, spec));
    }

    /** @brief Names a test case after its backbone. */
    std::string case_name(const ::testing::TestParamInfo<Backbone>& info)
    {
        return info.param.name;
    }

    class Medium_BackboneFile : public ::testing::TestWithParam<Backbone> {};

    class Large_BackboneOverfit : public SaTest::EngineTest,
                                  public ::testing::WithParamInterface<Backbone>
    {

    };
} // namespace

/** @brief Tests that the model file builds into the parameter count of the reference. */
TEST_P(Medium_BackboneFile, BuildsToTheParameterCountOfTheReference)
{
    const Config::ModelSpec spec = load_spec(GetParam());
    NN::ModelGraph model = build(spec);
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Shape sample = spec.input_shape;
    const Graph::ValueID x = builder.input(Shape{1, sample[0], sample[1], sample[2]}, "x");
    NN::BufferUpdateList updates;
    NN::HostTableList tables;
    NN::Trace trace = NN::Trace::training(builder, updates);
    trace.collect_tables(tables);

    SA_EXPECT_OK(model.trace(trace, x).status());

    EXPECT_EQ(SaTest::count_parameters(model), GetParam().parameters);
}

/** @brief Tests that the built model drives the loss of one batch to a tenth of its start. */
TEST_P(Large_BackboneOverfit, OverfitsOneBatchFromItsModelFile)
{
    const Backbone backbone = GetParam();
    Config::ModelSpec spec = load_spec(backbone);
    spec.input_shape = Shape{backbone.side, backbone.side, 3};
    NN::ModelGraph model = build(spec);
    const Train::CrossEntropyObjective objective(K_BATCH, K_CLASSES, DType::Float32);
    SA_ASSERT_OK_AND_ASSIGN(
        Train::TrainingGraph built,
        Train::build_training_graph(model, objective,
                                    Shape{K_BATCH, backbone.side, backbone.side, 3}));
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    Graph::TensorPool pool(*engine);
    SA_ASSERT_OK_AND_ASSIGN(std::vector<Optim::ParameterSlot> slots,
                            Train::bind_parameters(backend(), built, state, pool));
    ASSERT_TRUE(SaTest::status_is_ok(NN::initialize(backend(), state, NN::InitPolicy{})));
    Optim::AdamWOptions options;
    options.weight_decay = 0.0;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::AdamW> optimizer,
                            Optim::AdamW::make(backend(), slots, options));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::TrainingStep> step,
        Train::TrainingStep::make(backend(), built.graph, pool, *optimizer, {}));

    SushiBLAS::Tensor& images = pool.tensor(built.spec.inputs);
    std::vector<double> pixels(static_cast<std::size_t>(images.num_elements));
    SaTest::HostNoise(7).fill(pixels, 1.0);
    SaTest::write_tensor(images, pixels);
    std::vector<double> targets(static_cast<std::size_t>(K_BATCH * K_CLASSES), 0.0);
    targets[0] = 1.0;
    targets[static_cast<std::size_t>(K_CLASSES + 1)] = 1.0;
    SaTest::write_tensor(pool.tensor(built.spec.targets), targets);

    double first = 0.0;
    double last = 0.0;
    for (int update = 0; update < K_UPDATES; ++update)
    {
        ASSERT_TRUE(SaTest::status_is_ok(step->run()));
        last = SaTest::read_tensor(pool.tensor(built.spec.loss))[0];
        if (update == 0)
            first = last;
    }

    EXPECT_LT(last, 0.1 * first);
}

INSTANTIATE_TEST_SUITE_P(Files, Medium_BackboneFile, ::testing::ValuesIn(K_BACKBONES),
                         case_name);
INSTANTIATE_TEST_SUITE_P(Files, Large_BackboneOverfit, ::testing::ValuesIn(K_BACKBONES),
                         case_name);
