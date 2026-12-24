/**************************************************************************/
/* test_yolox_objective.cpp                                               */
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
 * @file test_yolox_objective.cpp
 * @brief Tests the leaves a YoloxObjective lists and declares, and what make() refuses.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/engine/engine.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/layer_registry.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/seeded_noise/host_noise.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/vision/blocks/decoupled_head.hpp>
#include <SushiAI/vision/training/two_pass_detection_step.hpp>
#include <SushiAI/vision/training/yolox_host_assignment.hpp>
#include <SushiAI/vision/training/yolox_objective.hpp>

#include "yolox_one_level_case.hpp"

using namespace SushiAI;
using SushiAI::YoloxOneLevelTest::make_facts;
using SushiAI::YoloxOneLevelTest::make_objective;
using Vision::Detect::GroundTruthBatch;
using Vision::Training::StepLosses;
using Vision::Training::YoloxLossSettings;
using Vision::Training::YoloxObjective;
// SaTest stays reachable inside a TEST_F body; see tests/vision/training/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the images per step. */
    constexpr std::int64_t K_BATCH = 2;

    /** @brief Holds the side of the square input in pixels. */
    constexpr std::int64_t K_SIDE = 32;

    /** @brief Seeds the input images. */
    constexpr std::uint64_t K_INPUT_SEED = 20261224ull;

    /** @brief Holds the steps the model trains. */
    constexpr int K_STEPS = 100;

    /** @brief Holds the step size of the SGD with momentum. */
    constexpr double K_LEARNING_RATE = 0.005;

    /** @brief Holds a model of one stride-4 level and two classes. */
    constexpr const char* K_MODEL = R"({
        "format_version": 2,
        "input": { "shape": [32, 32, 3] },
        "layers": [
            { "type": "conv2d", "filters": 16, "kernel": 3, "stride": 2, "padding": 1 },
            { "type": "silu" },
            { "type": "conv2d", "filters": 16, "kernel": 3, "stride": 2, "padding": 1 },
            { "type": "silu" },
            { "type": "decoupled_head", "classes": 2, "hidden": 16 }
        ],
        "outputs": [
            { "node": 4, "port": "level0.classes", "name": "level0.classes" },
            { "node": 4, "port": "level0.boxes", "name": "level0.boxes" },
            { "node": 4, "port": "level0.objectness", "name": "level0.objectness" }
        ]
    })";

    class Medium_YoloxOverfit : public SaTest::EngineTest {};

    /** @brief Builds K_MODEL over the layers of NN and the YOLOX head. */
    Result<NN::ModelGraph> build_model()
    {
        NN::NodeRegistry registry;
        SA_TRY(NN::register_layers(registry));
        SA_TRY(registry.add(
            NN::NodeEntry{"decoupled_head", &Vision::Blocks::make_decoupled_head_node}));

        SA_TRY_ASSIGN(const Config::Value root, Config::parse_json(K_MODEL, "<test>"));
        SA_TRY_ASSIGN(const Config::ModelSpec spec, Config::parse_model(root, "<test>"));
        return NN::build_model(registry, spec);
    }

    /** @brief Returns one truth box per image, in pixel corners. */
    GroundTruthBatch make_truth()
    {
        GroundTruthBatch truth;
        truth.batch = K_BATCH;
        truth.max_boxes = 1;
        truth.labels = {0, 1};
        truth.valid = {1, 1};
        truth.boxes = {4.0f, 4.0f, 20.0f, 20.0f, 12.0f, 8.0f, 28.0f, 28.0f};
        return truth;
    }
} // namespace

/** @brief Tests that declare adds every level leaf, the count and the L1 switch. */
TEST(Small_YoloxObjective, DeclaresEveryLeafAndTheL1Switch)
{
    SA_ASSERT_OK_AND_ASSIGN(const YoloxObjective objective, make_objective());

    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    Train::ObjectiveLeaves leaves;
    objective.declare(builder, leaves);

    EXPECT_EQ(objective.leaves().size(), 10u);
    EXPECT_EQ(leaves.all().size(), 12u);
    ASSERT_TRUE(leaves.has(SushiAI::Vision::Training::K_YOLOX_L1_SWITCH_ROLE));
    EXPECT_EQ(graph.value(leaves.at("yolox.class_targets.level0")).shape, (Shape{1, 1, 4, 1}));
}

/** @brief Tests that 0 L1 epochs declare neither the L1 leaves nor the switch. */
TEST(Small_YoloxObjective, NoL1EpochsDeclareNoL1Leaf)
{
    YoloxLossSettings settings;
    settings.l1_epochs = 0;
    SA_ASSERT_OK_AND_ASSIGN(const YoloxObjective objective, make_objective(settings));

    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    Train::ObjectiveLeaves leaves;
    objective.declare(builder, leaves);

    EXPECT_EQ(leaves.all().size(), 9u);
    EXPECT_FALSE(leaves.has("yolox.l1_targets.level0"));
    EXPECT_FALSE(leaves.has(SushiAI::Vision::Training::K_YOLOX_L1_SWITCH_ROLE));
}

/** @brief Tests that a batch of 0 is refused. */
TEST(Small_YoloxObjective, RefusesABatchOfZero)
{
    SA_EXPECT_FAILURE(YoloxObjective::make(make_facts(), SushiAI::Vision::Detect::Yolox::YoloxTask{},
                                           0, YoloxLossSettings{}),
                      StatusCode::InvalidDescription, "batch");
}

/** @brief Tests that a box gain of 0 is refused. */
TEST(Small_YoloxObjective, RefusesABoxGainOfZero)
{
    YoloxLossSettings settings;
    settings.box_gain = 0.0f;

    SA_EXPECT_FAILURE(make_objective(settings), StatusCode::InvalidDescription, "box_gain");
}

/** @brief Tests that the loss of the last step is at most half that of the first. */
TEST_F(Medium_YoloxOverfit, HalvesTheLossOnOneBatch)
{
    const Shape batch_shape{K_BATCH, K_SIDE, K_SIDE, 3};
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelGraph model, build_model());
    SA_ASSERT_OK_AND_ASSIGN(const Train::TracedStep probe,
                            Train::build_probe_graph(model, batch_shape));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<Train::OutputShape> outputs,
                            Train::list_output_shapes(probe.graph, probe.outputs));
    SA_ASSERT_OK_AND_ASSIGN(
        Vision::Training::YoloxModelFacts facts,
        Vision::Training::derive_yolox_model_facts(Shape{K_SIDE, K_SIDE, 3}, outputs));
    SA_ASSERT_OK_AND_ASSIGN(
        const Vision::Training::YoloxObjective objective,
        Vision::Training::YoloxObjective::make(std::move(facts),
                                               Vision::Detect::Yolox::YoloxTask{}, K_BATCH,
                                               Vision::Training::YoloxLossSettings{}));
    SA_ASSERT_OK_AND_ASSIGN(const Train::TrainingGraph built,
                            Train::build_training_graph(model, objective, batch_shape));
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                            NN::ModelState::create(backend().engine(), model));

    Graph::TensorPool pool(backend().engine());
    SA_ASSERT_OK_AND_ASSIGN(std::vector<Optim::ParameterSlot> slots,
                            Train::bind_parameters(backend(), built, state, pool));
    SA_EXPECT_OK(NN::initialize(backend(), state, NN::InitPolicy{}));
    SA_ASSERT_OK_AND_ASSIGN(std::vector<Train::BufferUpdateSlot> updates,
                            Train::bind_buffer_updates(built.updates, state, pool));
    Optim::SGDOptions options;
    options.learning_rate = K_LEARNING_RATE;
    options.momentum = 0.9;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::SGD> optimizer,
                            Optim::SGD::make(backend(), slots, options));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Vision::Training::YoloxHostAssignment> host,
                            Vision::Training::YoloxHostAssignment::make(objective));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Vision::Training::TwoPassDetectionStep> step,
        Vision::Training::TwoPassDetectionStep::make(
            backend(), *host, Vision::Training::K_YOLOX_GRADIENT_REDUCTION, built, pool,
            *optimizer, std::move(updates)));

    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor inputs,
                            allocate_tensor(backend().engine(), batch_shape));
    std::vector<double> values(static_cast<std::size_t>(inputs.num_elements));
    SaTest::HostNoise(K_INPUT_SEED).fill(values);
    SaTest::write_tensor(inputs, values);

    const GroundTruthBatch truth = make_truth();
    double first = 0.0;
    double last = 0.0;
    for (int run = 0; run < K_STEPS; ++run)
    {
        SA_ASSERT_OK_AND_ASSIGN(const StepLosses losses, step->run(inputs, truth));
        if (run == 0)
            first = losses.total;
        last = losses.total;
    }

    EXPECT_GT(first, 0.0);
    EXPECT_LE(last, 0.5 * first);
}
