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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/engine/engine.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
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
#include <tolerance.hpp>

#include "yolox_one_level_case.hpp"
#include "yolox_reference_case.hpp"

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

    /** @brief Holds the most steps the model trains. */
    constexpr int K_STEPS = 300;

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

/** @brief Tests that the loss falls to half that of the first step within K_STEPS steps. */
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
    SA_ASSERT_OK_AND_ASSIGN(const StepLosses first, step->run(inputs, truth));
    double lowest = first.total;
    for (int run = 1; run < K_STEPS && lowest > 0.5 * first.total; ++run)
    {
        SA_ASSERT_OK_AND_ASSIGN(const StepLosses losses, step->run(inputs, truth));
        lowest = std::min(lowest, losses.total);
    }

    EXPECT_GT(first.total, 0.0);
    EXPECT_LE(lowest, 0.5 * first.total);
}

namespace
{
    namespace Reference = SushiAI::YoloxReferenceTest;

    /**
     * @brief Holds the absolute bound of a loss term, the largest near 27: 1024 float32 unit
     *        roundoffs.
     */
    constexpr float K_TERM_TOLERANCE =
        static_cast<float>(1024.0 * TestSupport::unit_roundoff<float>());

    /**
     * @brief Holds the absolute bound of a gradient element, none above 1: 256 float32 unit
     *        roundoffs.
     */
    constexpr float K_GRADIENT_TOLERANCE =
        static_cast<float>(256.0 * TestSupport::unit_roundoff<float>());

    /** @brief Names a port of a level by its role and its channels. */
    struct PortColumn
    {
        const char* role;      /**< The role in the port's name. */
        std::int64_t channels; /**< Values per cell. */
    };

    /** @brief Lists the ports of one level. */
    constexpr PortColumn K_PORTS[] = {
        {"boxes", 4}, {"objectness", 1}, {"classes", Reference::K_CLASSES}};

    /**
     * @brief Holds the loss of the dump's objective over float32 port parameters, compiled with
     *        the gradient of every port; its leaves are those the host assignment writes.
     */
    class ReferenceProbe
    {
        public:
            /** @brief Builds, differentiates and compiles the loss on @p backend. */
            explicit ReferenceProbe(SushiAI::ExecutionBackend& backend) : pool_(backend.engine())
            {
                const Graph::GraphBuilder builder(graph_);
                // The description is fixed here, so a refusal is a defect: value() stops the test.
                const YoloxObjective objective = Reference::make_objective().value();
                host_ = Vision::Training::YoloxHostAssignment::make(objective).value();

                std::vector<Graph::ValueID> wrt;
                for (std::size_t level = 0; level < Reference::K_LEVELS; ++level)
                {
                    for (const PortColumn& port : K_PORTS)
                    {
                        const std::string name =
                            "level" + std::to_string(level) + "." + port.role;
                        const std::int64_t side = Reference::K_SIDES[level];
                        const Graph::ValueID id = builder.parameter(
                            Shape{Reference::K_BATCH, side, side, port.channels}, name,
                            DType::Float32);
                        SA_EXPECT_OK(outputs_.add(name, id));
                        names_.push_back(name);
                        wrt.push_back(id);
                    }
                }
                objective.declare(builder, leaves_);
                trace_ = objective.loss(builder, graph_, outputs_, leaves_).value();
                gradients_ = Autograd::differentiate(
                                 graph_, trace_.loss(),
                                 SushiRuntime::span<const Graph::ValueID>(wrt.data(), wrt.size()))
                                 .value();

                SA_EXPECT_OK(pool_.materialise_leaves(graph_));
                Result<std::unique_ptr<Graph::CompiledStep>> compiled =
                    Graph::CompiledStep::compile(backend, graph_, pool_);
                SA_EXPECT_OK(compiled);
                if (compiled.has_value())
                    step_ = std::move(compiled).value();
            }

            /**
             * @brief Writes the dump's ports, assigns its truth, writes every leaf with the L1
             *        switch at @p l1 and runs the step.
             */
            void run(SushiAI::Test::ReferenceFile& reference, bool l1)
            {
                ASSERT_NE(step_, nullptr);
                for (const std::string& name : names_)
                {
                    write(outputs_.at(name).value(),
                          Reference::floats_of(reference, "ports." + name));
                }
                host_->set_l1(l1);
                SA_EXPECT_OK(Reference::assign(*host_, reference));
                for (std::size_t leaf = 0; leaf < host_->leaves().size(); ++leaf)
                {
                    const Vision::Training::HostValue& described = host_->leaves()[leaf];
                    std::vector<float> values(static_cast<std::size_t>(described.elements));
                    SA_EXPECT_OK(host_->write_leaf(leaf, {values.data(), values.size()}));
                    write(leaves_.at(described.name), values);
                }
                SA_EXPECT_OK(step_->run());
            }

            /** @brief Returns the loss, then its box, objectness, class and L1 terms. */
            std::vector<float> losses()
            {
                namespace Training = Vision::Training;
                std::vector<float> values = read(trace_.loss());
                for (const std::string_view term :
                     {Training::K_YOLOX_BOX_VALUE, Training::K_YOLOX_OBJECTNESS_VALUE,
                      Training::K_YOLOX_CLASSES_VALUE, Training::K_YOLOX_L1_VALUE})
                    values.push_back(read(trace_.at(term)).front());
                return values;
            }

            /** @brief Compares the gradient of every port with the dump's of case @p prefix. */
            ::testing::AssertionResult gradients_match(SushiAI::Test::ReferenceFile& reference,
                                                       const std::string& prefix)
            {
                for (std::size_t port = 0; port < names_.size(); ++port)
                {
                    const std::vector<float> actual = read(gradients_[port]);
                    const std::vector<float> expected = Reference::floats_of(
                        reference, prefix + ".gradient." + names_[port]);
                    const ::testing::AssertionResult near = SushiAI::Test::near_reference(
                        {actual.data(), actual.size()}, {expected.data(), expected.size()},
                        K_GRADIENT_TOLERANCE);
                    if (!near)
                        return ::testing::AssertionFailure() << names_[port] << ": "
                                                             << near.message();
                }
                return ::testing::AssertionSuccess();
            }

        private:
            /** @brief Writes @p values into the tensor of @p id. */
            void write(Graph::ValueID id, const std::vector<float>& values)
            {
                const std::vector<double> widened(values.begin(), values.end());
                SaTest::write_tensor(pool_.tensor(id), widened);
            }

            /** @brief Returns the float32 elements of the tensor of @p id. */
            std::vector<float> read(Graph::ValueID id)
            {
                const std::vector<double> values = SaTest::read_tensor(pool_.tensor(id));
                return std::vector<float>(values.begin(), values.end());
            }

            Graph::Graph graph_;                        /**< @brief Holds the loss graph. */
            Graph::TensorPool pool_;                    /**< @brief Holds its tensors. */
            std::unique_ptr<Graph::CompiledStep> step_; /**< @brief Holds the compiled step. */
            std::unique_ptr<Vision::Training::YoloxHostAssignment> host_; /**< @brief Assigns. */
            NN::ModelOutputs outputs_;                  /**< @brief Holds the port ids. */
            Train::ObjectiveLeaves leaves_;             /**< @brief Holds the leaf ids. */
            Train::LossTrace trace_;                    /**< @brief Holds the loss and terms. */
            std::vector<std::string> names_;            /**< @brief Names each port. */
            std::vector<Graph::ValueID> gradients_;     /**< @brief Holds the port gradients. */
    };

    /** @brief Names one dump of the reference by the state of the L1 term. */
    struct L1Case
    {
        const char* name; /**< The prefix of its tensors. */
        bool l1;          /**< Whether the L1 term is added. */
    };

    class Medium_YoloxObjectiveReference : public SaTest::EngineTest,
                                           public ::testing::WithParamInterface<L1Case> {};
} // namespace

/** @brief Tests that the loss and each term, before the box gain, equal YOLOX's. */
TEST_P(Medium_YoloxObjectiveReference, TheLossTermsEqualTheReference)
{
    SA_OPEN_REFERENCE_OR_SKIP(reference, Reference::K_FILE);
    ReferenceProbe probe(backend());
    const std::string prefix = std::string(GetParam().name) + ".loss.";

    probe.run(reference, GetParam().l1);

    std::vector<float> expected;
    for (const char* term : {"total", "box", "objectness", "classes", "l1"})
        expected.push_back(Reference::floats_of(reference, prefix + term).front());
    const std::vector<float> actual = probe.losses();
    EXPECT_TRUE(SushiAI::Test::near_reference({actual.data(), actual.size()},
                                              {expected.data(), expected.size()},
                                              K_TERM_TOLERANCE));
}

/** @brief Tests that the gradient of every port equals the one YOLOX's backward leaves. */
TEST_P(Medium_YoloxObjectiveReference, ThePortGradientsEqualTheReference)
{
    SA_OPEN_REFERENCE_OR_SKIP(reference, Reference::K_FILE);
    ReferenceProbe probe(backend());

    probe.run(reference, GetParam().l1);

    EXPECT_TRUE(probe.gradients_match(reference, GetParam().name));
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Medium_YoloxObjectiveReference,
    ::testing::Values(L1Case{"with_l1", true}, L1Case{"without_l1", false}),
    [](const ::testing::TestParamInfo<L1Case>& row)
    { return std::string(row.param.l1 ? "WithL1" : "WithoutL1"); });
