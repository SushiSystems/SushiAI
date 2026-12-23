/**************************************************************************/
/* test_anchor_training_step.cpp                                          */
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
 * @file test_anchor_training_step.cpp
 * @brief Tests on an engine that a two-head model trains one step on the deltas of its heads.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiAI/data/input.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/vision/detect/anchor/shape_ratio_assignment.hpp>
#include <SushiAI/vision/training/anchor_head.hpp>
#include <SushiAI/vision/training/head_delta_rule.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/batch_norm2d.hpp>
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/leaky_relu.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/seeded_noise/host_noise.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/batch_step_factory.hpp>
#include <SushiAI/train/buffer_update_recorder.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_step.hpp>
#include <SushiAI/vision/detect/anchor/anchor_layout.hpp>
#include <SushiAI/vision/detect/anchor/head_cost.hpp>
#include <SushiAI/vision/detect/anchor/head_delta.hpp>
#include <SushiAI/vision/detect/anchor/head_options.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/training/anchor_objective.hpp>
#include <SushiAI/vision/training/anchor_training_step.hpp>
#include <SushiAI/vision/training/shape_ratio_head_delta_rule.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/vision/training/README.md.
namespace SaTest = SushiAI::Test;
using Graph::TensorPool;
using Vision::Detect::Anchor::AnchorLayout;
using Vision::Detect::Anchor::HeadCost;
using Vision::Detect::Anchor::HeadDelta;
using Vision::Detect::Anchor::NetworkSize;
using Vision::Detect::GroundTruthBatch;
using Vision::Training::AnchorHead;
using Vision::Training::AnchorObjective;
using Vision::Training::AnchorTrainingStep;

namespace
{
    class Medium_AnchorTrainingStep : public SaTest::EngineTest {};

    /**
     * @brief Provides a host backend for the refusals a step makes before it launches a task.
     *
     * The step is built and refused on the host engine, so no device is reached.
     */
    class Small_AnchorTrainingStep : public ::testing::Test
    {
        protected:
            /** @brief Returns the backend whose tasks run on the host. */
            SushiAI::ExecutionBackend& backend()
            {
                return host_;
            }

        private:
            /** @brief Holds the host backend. */
            SushiAI::HostExecutionBackend host_;
    };

    /** @brief Holds the images per step. */
    constexpr std::int64_t K_BATCH = 2;

    /** @brief Holds the side of the square network input in pixels. */
    constexpr std::int64_t K_NETWORK_SIDE = 8;

    /** @brief Holds the channels both normalised convolutions produce. */
    constexpr std::int64_t K_BODY_CHANNELS = 8;

    /** @brief Holds the classes of both heads. */
    constexpr std::int64_t K_CLASSES = 2;

    /** @brief Holds the channels of a head: two anchors of 5 + K_CLASSES entries. */
    constexpr std::int64_t K_HEAD_CHANNELS = 14;

    /** @brief Holds the positions of the 4 by 4 grid over both images. */
    constexpr std::int64_t K_FINE_POSITIONS = K_BATCH * 4 * 4;

    /** @brief Holds the step size of the plain SGD the cases train with. */
    constexpr double K_LEARNING_RATE = 0.1;

    /** @brief Seeds the input image. */
    constexpr std::uint64_t K_INPUT_SEED = 20261009ull;

    /**
     * @brief Holds the absolute Bounds, relative to the value, a double sum of some hundred float32
     *        squares: 16777216 times the double unit roundoff, the smallest power of two not
     *        tighter than the earlier 1e-9.
     */
    constexpr double K_COST_TOLERANCE = 16777216.0 * TestSupport::unit_roundoff<double>();

    /**
     * @brief Holds the Bounds the absolute error of a float32 value of order one after one update:
     *        256 times the float unit roundoff, the smallest power of two not tighter than the
     *        earlier 1e-5.
     */
    constexpr double K_UPDATE_TOLERANCE = 256.0 * TestSupport::unit_roundoff<float>();

    /** @brief Holds the least change of a value that counts as having moved. */
    constexpr double K_MOVED = 1e-7;

    /** @brief Holds the least batch mean at which one blend and two blends differ visibly. */
    constexpr double K_VISIBLE_MEAN = 1e-2;

    /** @brief Holds the truths each head takes: A and C go to head 0, B to head 1. */
    constexpr std::int64_t K_ASSIGNMENTS[] = {2, 1};

    /** @brief Returns a 1 by 1 convolution with a bias onto the channels of a head. */
    NN::Conv2d head_convolution()
    {
        NN::Conv2d convolution = NN::Conv2d::same_padded(K_BODY_CHANNELS, K_HEAD_CHANNELS, 1, 1);
        convolution.use_bias = true;
        return convolution;
    }

    /**
     * @brief Builds two normalised stride-2 convolutions with a head behind each.
     * @return A model over [8, 8, 3] that publishes "head.0" on a 4 by 4 grid, "head.1" on a
     *         2 by 2 grid, and "stem", the first convolution before its normalisation.
     */
    [[nodiscard]] Result<NN::ModelGraph> build_two_head_model()
    {
        NN::ModelGraph model(Shape{K_NETWORK_SIDE, K_NETWORK_SIDE, 3});
        const NN::NormOptions norm{};

        SA_TRY_ASSIGN(const NN::NodeRef stem,
                      model.add("stem", NN::Conv2d::same_padded(3, K_BODY_CHANNELS, 3, 2),
                                model.input()));
        SA_TRY_ASSIGN(const NN::NodeRef stem_norm,
                      model.add("stem_norm", NN::BatchNorm2d(K_BODY_CHANNELS, norm), stem));
        SA_TRY_ASSIGN(const NN::NodeRef stem_act,
                      model.add("stem_act", NN::LeakyReLU{0.1}, stem_norm));
        SA_TRY_ASSIGN(const NN::NodeRef fine, model.add("fine", head_convolution(), stem_act));

        SA_TRY_ASSIGN(const NN::NodeRef down,
                      model.add("down",
                                NN::Conv2d::same_padded(K_BODY_CHANNELS, K_BODY_CHANNELS, 3, 2),
                                stem_act));
        SA_TRY_ASSIGN(const NN::NodeRef down_norm,
                      model.add("down_norm", NN::BatchNorm2d(K_BODY_CHANNELS, norm), down));
        SA_TRY_ASSIGN(const NN::NodeRef down_act,
                      model.add("down_act", NN::LeakyReLU{0.1}, down_norm));
        SA_TRY_ASSIGN(const NN::NodeRef coarse,
                      model.add("coarse", head_convolution(), down_act));

        SA_TRY(model.output("head.0", fine));
        SA_TRY(model.output("head.1", coarse));
        SA_TRY(model.output("stem", stem));

        return model;
    }

    /** @brief Returns four anchors as fractions of the input, two for each head. */
    AnchorLayout two_head_layout()
    {
        AnchorLayout layout;
        layout.anchors = {{0.2f, 0.2f}, {0.4f, 0.3f}, {0.5f, 0.6f}, {0.9f, 0.8f}};
        layout.head_anchors = {{0, 1}, {2, 3}};
        return layout;
    }

    /** @brief Returns the two heads under the names @p fine and @p coarse. */
    std::vector<AnchorHead> two_heads(std::string fine, std::string coarse)
    {
        std::vector<AnchorHead> heads(2);
        heads[0].output = std::move(fine);
        heads[0].shape = {K_BATCH, 4, 4};
        heads[0].options.num_classes = K_CLASSES;
        heads[1].output = std::move(coarse);
        heads[1].shape = {K_BATCH, 2, 2};
        heads[1].options.num_classes = K_CLASSES;
        return heads;
    }

    /**
     * @brief Returns three truths in pixel corners over two images, padded to two rows.
     *
     * A is 0.25 by 0.25 of the input and nearest anchor 0; B is 0.875 by 0.75 and nearest
     * anchor 3; C is 0.25 by 0.375 and nearest anchor 1. Image 1 holds C and a padding row.
     */
    GroundTruthBatch make_truth()
    {
        GroundTruthBatch truth;
        truth.batch = K_BATCH;
        truth.max_boxes = 2;
        truth.labels = {0, 1, 1, 0};
        truth.valid = {1, 1, 1, 0};
        truth.boxes = {1.0f, 1.0f, 3.0f, 3.0f, 1.0f, 1.0f, 8.0f, 7.0f,
                       4.0f, 4.0f, 6.0f, 7.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        return truth;
    }

    /** @brief Returns a [2, 8, 8, 3] tensor of seeded values in (-1, 1). */
    [[nodiscard]] Result<SushiBLAS::Tensor> seeded_inputs(SushiBLAS::Engine& engine)
    {
        SA_TRY_ASSIGN(SushiBLAS::Tensor inputs,
                      allocate_tensor(engine,
                                      Shape{K_BATCH, K_NETWORK_SIDE, K_NETWORK_SIDE, 3}));

        std::vector<double> values(static_cast<std::size_t>(inputs.num_elements));
        SaTest::HostNoise(K_INPUT_SEED).fill(values);
        SaTest::write_tensor(inputs, values);

        return inputs;
    }

    /** @brief Holds a two-head model, both of its graphs and the step over them. */
    struct TwoHeadCase
    {
        /**
         * @brief Builds everything the step is made from and sets @c ready on success.
         * @param heads The heads the objective describes.
         * @param rule The objective's rule; null builds it with Darknet's.
         */
        void prepare(SushiAI::ExecutionBackend& backend, std::vector<AnchorHead> heads,
                     std::shared_ptr<const Vision::Training::HeadDeltaRule> rule = nullptr)
        {
            const Shape batch_shape{K_BATCH, K_NETWORK_SIDE, K_NETWORK_SIDE, 3};

            SA_ASSERT_OK_AND_ASSIGN(model, build_two_head_model());
            if (rule == nullptr)
            {
                SA_ASSERT_OK_AND_ASSIGN(
                    objective, AnchorObjective::make(NetworkSize{K_NETWORK_SIDE, K_NETWORK_SIDE},
                                                     two_head_layout(), std::move(heads)));
            }
            else
            {
                SA_ASSERT_OK_AND_ASSIGN(
                    objective,
                    AnchorObjective::make(NetworkSize{K_NETWORK_SIDE, K_NETWORK_SIDE},
                                          two_head_layout(), std::move(heads), std::move(rule)));
            }

            // The graph is built with the names the model publishes, whatever @p heads says.
            SA_ASSERT_OK_AND_ASSIGN(
                const AnchorObjective trained,
                AnchorObjective::make(NetworkSize{K_NETWORK_SIDE, K_NETWORK_SIDE},
                                      two_head_layout(), two_heads("head.0", "head.1")));
            SA_ASSERT_OK_AND_ASSIGN(built,
                                    Train::build_training_graph(*model, trained, batch_shape));
            SA_ASSERT_OK_AND_ASSIGN(state, NN::ModelState::create(backend.engine(), *model));

            training_pool = std::make_unique<TensorPool>(backend.engine());
            SA_ASSERT_OK_AND_ASSIGN(std::vector<Optim::ParameterSlot> slots,
                                    Train::bind_parameters(backend, built, *state, *training_pool));

            // The last weight stays drawn, so both heads start away from zero.
            NN::InitPolicy policy;
            policy.zero_final_layer = false;
            SA_EXPECT_OK(NN::initialize(backend, *state, policy));

            SA_ASSERT_OK_AND_ASSIGN(
                updates, Train::bind_buffer_updates(built.updates, *state, *training_pool));

            Optim::SGDOptions options;
            options.learning_rate = K_LEARNING_RATE;
            SA_ASSERT_OK_AND_ASSIGN(optimizer, Optim::SGD::make(backend, slots, options));

            ready = true;
        }

        /** @brief Makes the step over the prepared parts; @c step stays null on a failure. */
        void make_step(SushiAI::ExecutionBackend& backend, std::size_t batches_per_update = 1)
        {
            Train::BatchStepOptions step_options;
            step_options.batches_per_update = batches_per_update;
            SA_ASSERT_OK_AND_ASSIGN(
                step, AnchorTrainingStep::make(backend, *objective, built, *training_pool,
                                               *optimizer, std::move(updates), step_options));
        }

        /** @brief Returns the float32 elements of the output the step published as @p name. */
        std::vector<float> forward_output(const std::string& name) const
        {
            const Result<const SushiBLAS::Tensor*> found = step->output(name);
            SA_EXPECT_OK(found);
            if (!found.has_value())
                return {};

            Result<std::vector<float>> values = ::SushiAI::read_elements<float>(*found.value());
            SA_EXPECT_OK(values.status());
            return values.has_value() ? std::move(values).value() : std::vector<float>();
        }

        /** @brief Returns the elements of the state entry @p name, or none when it is absent. */
        std::vector<double> state_values(const std::string& name)
        {
            const Result<SushiBLAS::Tensor*> found = state->tensor(name);
            SA_EXPECT_OK(found);
            return found.has_value() ? SaTest::read_tensor(*found.value())
                                     : std::vector<double>{};
        }

        std::optional<NN::ModelGraph> model;        /**< @brief Holds the two-head model. */
        std::optional<AnchorObjective> objective;   /**< @brief Holds what the step is given. */
        Train::TrainingGraph built;                 /**< @brief Holds the training graph. */
        std::optional<NN::ModelState> state;        /**< @brief Holds the one shared state. */
        std::unique_ptr<TensorPool> training_pool;  /**< @brief Holds the training values. */
        std::vector<Train::BufferUpdateSlot> updates; /**< @brief Holds the running updates. */
        std::unique_ptr<Optim::SGD> optimizer;      /**< @brief Holds the plain SGD. */
        std::unique_ptr<AnchorTrainingStep> step;   /**< @brief Holds the step under test. */
        bool ready = false;                         /**< @brief Tells whether prepare() ended. */
    };

    /** @brief Returns @p values widened to double. */
    std::vector<double> widened(const std::vector<float>& values)
    {
        return std::vector<double>(values.begin(), values.end());
    }

    /** @brief Returns the sum of the squares of @p values. */
    double sum_of_squares(const std::vector<float>& values)
    {
        double squares = 0.0;
        for (const float value : values)
            squares += static_cast<double>(value) * static_cast<double>(value);

        return squares;
    }

    /** @brief Returns the sum over the positions of each channel of a [positions, channels] map. */
    std::vector<double> channel_sums(const std::vector<float>& map, std::size_t positions,
                                     std::size_t channels)
    {
        std::vector<double> sums(channels, 0.0);
        for (std::size_t position = 0; position < positions; ++position)
        {
            for (std::size_t channel = 0; channel < channels; ++channel)
                sums[channel] += static_cast<double>(map[position * channels + channel]);
        }

        return sums;
    }

    /** @brief Returns @p values each multiplied by @p factor and added to the same of @p base. */
    std::vector<double> base_plus_scaled(const std::vector<double>& base,
                                         const std::vector<double>& values, double factor)
    {
        std::vector<double> result;
        for (std::size_t i = 0; i < base.size(); ++i)
            result.push_back(base[i] + factor * values[i]);

        return result;
    }

    /** @brief Expects each element of @p actual within K_UPDATE_TOLERANCE of @p expected. */
    void expect_updates_near(const std::vector<double>& actual,
                             const std::vector<double>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i)
            EXPECT_NEAR(actual[i], expected[i], K_UPDATE_TOLERANCE) << "channel " << i;
    }

    /** @brief Returns the largest absolute difference between @p a and @p b. */
    double largest_difference(const std::vector<double>& a, const std::vector<double>& b)
    {
        double largest = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            largest = std::max(largest, std::abs(a[i] - b[i]));

        return largest;
    }

    /** @brief Returns the largest absolute element of @p values. */
    double largest_magnitude(const std::vector<double>& values)
    {
        double largest = 0.0;
        for (const double value : values)
            largest = std::max(largest, std::abs(value));

        return largest;
    }

    /** @brief Returns the delta compute_head_delta gives head @p head alone on @p truth. */
    HeadDelta delta_of_head(TwoHeadCase& model, const GroundTruthBatch& truth, std::size_t head)
    {
        const AnchorHead& described = model.objective->heads()[head];
        const std::vector<float> forward = model.forward_output(described.output);
        HeadDelta expected;
        SA_EXPECT_OK(Vision::Detect::Anchor::compute_head_delta(
            SushiRuntime::span<const float>(forward.data(), forward.size()), described.shape,
            described.options, model.objective->layout(), static_cast<std::int64_t>(head),
            described.training, truth, model.objective->network(), expected));

        return expected;
    }

    /** @brief Returns the values the step fed to the delta leaf of head @p head. */
    std::vector<double> fed_to_head(TwoHeadCase& model, std::size_t head)
    {
        return SaTest::read_tensor(model.training_pool->tensor(
            model.built.leaves.at(model.objective->leaf_role(head))));
    }
} // namespace

/** @brief Tests that each leaf holds the delta of its forward-only head, element for element. */
TEST_F(Medium_AnchorTrainingStep, TheLeavesFedAreTheDeltasOfTheHeads)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);
    model.make_step(backend());
    ASSERT_NE(model.step, nullptr);

    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor inputs, seeded_inputs(*engine));
    const GroundTruthBatch truth = make_truth();

    SA_ASSERT_OK_AND_ASSIGN(const HeadCost cost, model.step->run(inputs, truth));

    const HeadDelta fine = delta_of_head(model, truth, 0);
    const HeadDelta coarse = delta_of_head(model, truth, 1);
    EXPECT_EQ(fine.assignments, K_ASSIGNMENTS[0]);
    EXPECT_EQ(coarse.assignments, K_ASSIGNMENTS[1]);
    EXPECT_EQ(fed_to_head(model, 0), widened(fine.delta));
    EXPECT_EQ(fed_to_head(model, 1), widened(coarse.delta));

    // A squared-error head stores the sum of its squared deltas, and the total divides by 2.
    const double squares = sum_of_squares(fine.delta) + sum_of_squares(coarse.delta);
    EXPECT_GT(squares, 0.0);
    EXPECT_NEAR(cost.stored, squares, K_COST_TOLERANCE * squares);
    EXPECT_NEAR(cost.total, squares / static_cast<double>(K_BATCH), K_COST_TOLERANCE * squares);
}

/** @brief Tests that the step names the input its leaf holds, past the batch axis. */
TEST_F(Medium_AnchorTrainingStep, TheInputDescriptionIsTheLeafPastItsBatchAxis)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);
    model.make_step(backend());
    ASSERT_NE(model.step, nullptr);

    SA_ASSERT_OK_AND_ASSIGN(const Data::InputDescription described,
                            model.step->input_description());

    EXPECT_EQ(described.sample_shape, (Shape{K_NETWORK_SIDE, K_NETWORK_SIDE, 3}));
    EXPECT_EQ(described.dtype, DType::Float32);
}

/** @brief Tests that a step under the shape-ratio rule feeds that rule's deltas and cost. */
TEST_F(Medium_AnchorTrainingStep, TheShapeRatioRuleFeedsItsDeltasAndItsLoss)
{
    std::vector<AnchorHead> heads = two_heads("head.0", "head.1");
    for (AnchorHead& head : heads)
    {
        head.options.scale_xy = 2.0f;
        head.options.size = Vision::Detect::Anchor::SizeForm::SquaredSigmoid;
    }
    const auto rule = std::make_shared<const Vision::Training::ShapeRatioHeadDeltaRule>(
        Vision::Detect::Anchor::ShapeRatioOptions{});

    TwoHeadCase model;
    model.prepare(backend(), heads, rule);
    ASSERT_TRUE(model.ready);
    model.make_step(backend());
    ASSERT_NE(model.step, nullptr);

    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor inputs, seeded_inputs(*engine));
    const GroundTruthBatch truth = make_truth();
    SA_ASSERT_OK_AND_ASSIGN(const HeadCost cost, model.step->run(inputs, truth));

    std::vector<std::vector<float>> forward;
    std::vector<SushiRuntime::span<const float>> views;
    for (const AnchorHead& head : model.objective->heads())
        forward.push_back(model.forward_output(head.output));
    for (const std::vector<float>& values : forward)
        views.emplace_back(values.data(), values.size());

    Vision::Training::HeadDeltaBatch batch;
    batch.network = model.objective->network();
    batch.layout = &model.objective->layout();
    batch.heads = SushiRuntime::span<const AnchorHead>(model.objective->heads().data(),
                                                       model.objective->heads().size());
    batch.outputs =
        SushiRuntime::span<const SushiRuntime::span<const float>>(views.data(), views.size());
    batch.truth = &truth;
    std::vector<HeadDelta> expected(2);
    SA_ASSERT_OK_AND_ASSIGN(
        const HeadCost reported,
        rule->compute(batch, SushiRuntime::span<HeadDelta>(expected.data(), expected.size())));

    EXPECT_GT(expected[0].assignments, 0);
    EXPECT_GT(expected[1].assignments, 0);
    EXPECT_EQ(fed_to_head(model, 0), widened(expected[0].delta));
    EXPECT_EQ(fed_to_head(model, 1), widened(expected[1].delta));

    EXPECT_GT(reported.total, 0.0);
    EXPECT_NEAR(cost.total, reported.total, K_COST_TOLERANCE * reported.total);
    EXPECT_NEAR(cost.box + cost.non_box, cost.total, K_COST_TOLERANCE * reported.total);
}

/** @brief Tests that one step moves a head's bias by rate / batch times the delta's sum. */
TEST_F(Medium_AnchorTrainingStep, OneStepMovesAHeadBiasAlongItsDelta)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);
    model.make_step(backend());
    ASSERT_NE(model.step, nullptr);

    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor inputs, seeded_inputs(*engine));
    const std::vector<double> before = model.state_values("fine.bias");
    ASSERT_EQ(before.size(), static_cast<std::size_t>(K_HEAD_CHANNELS));

    SA_EXPECT_OK(model.step->run(inputs, make_truth()));

    const std::vector<double> after = model.state_values("fine.bias");
    ASSERT_EQ(after.size(), before.size());
    const std::vector<float>& delta = model.step->deltas()[0].delta;
    ASSERT_EQ(delta.size(), static_cast<std::size_t>(K_FINE_POSITIONS * K_HEAD_CHANNELS));

    // The gradient at a bias is -(1 / batch) times its channel's deltas over every position.
    const std::vector<double> sums = channel_sums(delta, K_FINE_POSITIONS, K_HEAD_CHANNELS);
    expect_updates_near(after, base_plus_scaled(before, sums, K_LEARNING_RATE /
                                                                  static_cast<double>(K_BATCH)));
    EXPECT_GT(largest_difference(after, before), K_MOVED) << "no bias of head.0 moved";
}

/** @brief Tests that the two passes of one step blend a running mean once, not twice. */
TEST_F(Medium_AnchorTrainingStep, OneStepBlendsARunningMeanOnce)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);
    model.make_step(backend());
    ASSERT_NE(model.step, nullptr);

    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor inputs, seeded_inputs(*engine));
    const std::vector<double> before = model.state_values("stem_norm.running_mean");
    ASSERT_EQ(before.size(), static_cast<std::size_t>(K_BODY_CHANNELS));

    SA_EXPECT_OK(model.step->run(inputs, make_truth()));

    const std::vector<double> after = model.state_values("stem_norm.running_mean");
    ASSERT_EQ(after.size(), before.size());
    const std::vector<float> stem = model.forward_output("stem");
    ASSERT_EQ(stem.size(), static_cast<std::size_t>(K_FINE_POSITIONS * K_BODY_CHANNELS));

    const double momentum = NN::NormOptions{}.momentum;
    std::vector<double> means = channel_sums(stem, K_FINE_POSITIONS, K_BODY_CHANNELS);
    for (double& mean : means)
        mean /= static_cast<double>(K_FINE_POSITIONS);

    std::vector<double> scaled_before;
    for (const double value : before)
        scaled_before.push_back((1.0 - momentum) * value);
    expect_updates_near(after, base_plus_scaled(scaled_before, means, momentum));
    const double largest_mean = largest_magnitude(means);

    // A second blend would add momentum * (1 - momentum) * mean, 0.09 of the mean.
    EXPECT_GT(largest_mean, K_VISIBLE_MEAN) << "the batch means are too small to tell";
}

/** @brief Tests that a valid row whose centre lies right of the input is refused by its row. */
TEST_F(Small_AnchorTrainingStep, ACentreOutsideTheInputIsRefused)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);
    model.make_step(backend());
    ASSERT_NE(model.step, nullptr);

    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor inputs, seeded_inputs(backend().engine()));
    GroundTruthBatch truth = make_truth();
    // Row 0 of image 1 moves to corners 7 and 9 along the columns: a centre of exactly 1.
    truth.boxes[8] = 7.0f;
    truth.boxes[10] = 9.0f;

    SA_EXPECT_FAILURE(model.step->run(inputs, truth), StatusCode::InvalidDescription,
                      "truth row 0 of image 1", "centre");
}

/** @brief Tests that make refuses a training pool that holds no input leaf. */
TEST_F(Small_AnchorTrainingStep, MakeRefusesAPoolWithoutTheInputLeaf)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);
    Graph::TensorPool empty(backend().engine());

    SA_EXPECT_FAILURE(
        AnchorTrainingStep::make(backend(), *model.objective, model.built, empty,
                                 *model.optimizer, {}),
        StatusCode::InvalidDescription, "input leaf",
        "bound in the training pool");
}

/** @brief Tests that an objective naming a head the model lacks is refused by that name. */
TEST_F(Small_AnchorTrainingStep, AnObjectiveNamingAnUnpublishedHeadIsRefused)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.9"));
    ASSERT_TRUE(model.ready);

    SA_EXPECT_FAILURE(
        AnchorTrainingStep::make(backend(), *model.objective, model.built, *model.training_pool,
                                 *model.optimizer, std::move(model.updates)),
        StatusCode::InvalidDescription, "head.9");
}

/** @brief Tests that a host stage reading a value the graph lacks is refused with the count. */
TEST_F(Small_AnchorTrainingStep, AHostStageThatReadsAValueTheGraphLacksIsRefused)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);

    Train::TrainingStepOptions options;
    options.host_stage.reads = {
        static_cast<Graph::ValueID>(model.built.graph.value_count())};
    SA_EXPECT_FAILURE(Train::TrainingStep::make(backend(), model.built.graph,
                                                *model.training_pool, *model.optimizer,
                                                std::move(model.updates), options),
                      StatusCode::InvalidDescription, "The host stage reads value",
                      "values");
}

/** @brief Tests that a stage placed behind a reader of a leaf it writes is refused. */
TEST_F(Small_AnchorTrainingStep, AHostStageBehindAReaderOfItsLeafIsRefused)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);

    // The loss reads the delta leaf, so a stage that waits for the loss comes too late.
    Train::TrainingStepOptions options;
    options.host_stage.reads = {model.built.spec.loss};
    options.host_stage.writes = {model.built.leaves.at(model.objective->leaf_role(0))};
    SA_EXPECT_FAILURE(Train::TrainingStep::make(backend(), model.built.graph,
                                                *model.training_pool, *model.optimizer,
                                                std::move(model.updates), options),
                      StatusCode::InvalidDescription, "before the host stage",
                      "which the stage writes");
}

/** @brief Tests that a step compiled without a host stage refuses host work and calls none. */
TEST_F(Small_AnchorTrainingStep, AStepWithoutAHostStageRefusesHostWork)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);

    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::TrainingStep> step,
        Train::TrainingStep::make(backend(), model.built.graph, *model.training_pool,
                                  *model.optimizer, std::move(model.updates)));
    EXPECT_FALSE(step->has_host_stage());
    EXPECT_EQ(step->lead(), nullptr);

    bool is_called = false;
    SA_EXPECT_FAILURE(step->run([&is_called]()
    {
        is_called = true;
        return Status();
    }),
                      StatusCode::InvalidDescription, "without a host stage");
    EXPECT_FALSE(is_called);
    EXPECT_EQ(step->step().run_count(), 0u);
}

/** @brief Tests that a restored run count is the count of both parts of the step. */
TEST_F(Medium_AnchorTrainingStep, ARestoredRunCountIsTheCountOfBothParts)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);
    model.make_step(backend());
    ASSERT_NE(model.step, nullptr);
    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor inputs, seeded_inputs(*engine));

    SA_EXPECT_OK(model.step->restore_run_count(4));
    ASSERT_NE(model.step->training().lead(), nullptr);
    EXPECT_EQ(model.step->training().lead()->run_count(), 4u);
    EXPECT_EQ(model.step->run_count(), 4u);

    SA_EXPECT_OK(model.step->run(inputs, make_truth()));
    EXPECT_EQ(model.step->training().lead()->run_count(), 5u);
    EXPECT_EQ(model.step->run_count(), 5u);

    SA_EXPECT_FAILURE(model.step->restore_run_count(2), StatusCode::InvalidDescription,
                      "before its first run", "run 5");
}

/** @brief Tests that four equal micro batches under the Darknet rule move weights as one. */
TEST_F(Medium_AnchorTrainingStep, FourEqualMicroBatchesMoveTheWeightsOfOneBatch)
{
    TwoHeadCase single;
    single.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(single.ready);
    single.make_step(backend());
    ASSERT_NE(single.step, nullptr);

    TwoHeadCase accumulated;
    accumulated.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(accumulated.ready);
    accumulated.make_step(backend(), 4);
    ASSERT_NE(accumulated.step, nullptr);

    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor inputs, seeded_inputs(*engine));
    const std::vector<double> before = accumulated.state_values("fine.bias");

    SA_EXPECT_OK(single.step->run(inputs, make_truth()));
    for (int micro = 0; micro < 4; ++micro)
        SA_EXPECT_OK(accumulated.step->run(inputs, make_truth()));
    EXPECT_EQ(accumulated.state_values("fine.bias"), before) << "a micro batch updated";

    SA_EXPECT_OK(accumulated.step->apply_update());

    expect_updates_near(accumulated.state_values("fine.bias"), single.state_values("fine.bias"));
    expect_updates_near(accumulated.state_values("coarse.bias"),
                        single.state_values("coarse.bias"));
    expect_updates_near(accumulated.state_values("stem.weight"),
                        single.state_values("stem.weight"));
    EXPECT_GT(largest_difference(single.state_values("fine.bias"), before), K_MOVED);
}

/** @brief Tests that a step of one batch per update has no update to apply. */
TEST_F(Small_AnchorTrainingStep, ApplyingAnUpdateOfAOneBatchStepIsRefused)
{
    TwoHeadCase model;
    model.prepare(backend(), two_heads("head.0", "head.1"));
    ASSERT_TRUE(model.ready);
    model.make_step(backend());
    ASSERT_NE(model.step, nullptr);

    SA_EXPECT_FAILURE(model.step->apply_update(), StatusCode::InvalidDescription,
                      "waits for an update");
}
