/**************************************************************************/
/* test_anchor_training_loop.cpp                                          */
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
 * @file test_anchor_training_loop.cpp
 * @brief Tests the loop that drives an anchor training step over a dataset.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/vision/training/anchor_head.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/materialised_dataset.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/cosine_schedule.hpp>
#include <SushiAI/optim/cosine_schedule_section.hpp>
#include <SushiAI/optim/rate_schedule.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/optim/step_schedule.hpp>
#include <SushiAI/optim/step_schedule_section.hpp>
#include <SushiAI/train/buffer_update_recorder.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/vision/detect/anchor/anchor_layout.hpp>
#include <SushiAI/vision/detect/anchor/head_options.hpp>
#include <SushiAI/vision/training/anchor_objective.hpp>
#include <SushiAI/vision/training/anchor_training_loop.hpp>
#include <SushiAI/vision/training/anchor_training_step.hpp>
#include <SushiAI/vision/training/truth_from_roles.hpp>

#include "detection_loop_support.hpp"
#include <tolerance.hpp>

using namespace SushiAI;
using namespace SushiAI::DetectionLoopTest;
// SaTest stays reachable inside a TEST_F body; see tests/vision/training/README.md.
namespace SaTest = SushiAI::Test;
using Graph::TensorPool;
using Vision::Training::AnchorHead;
using Vision::Training::AnchorLoopOptions;
using Vision::Training::AnchorObjective;
using Vision::Training::AnchorProgress;
using Vision::Training::AnchorRunReport;
using Vision::Training::AnchorTrainingStep;
using Vision::Training::run_anchor_training;

namespace
{
    /** @brief Holds the images per step. */
    constexpr std::int64_t K_BATCH = 2;

    /** @brief Holds the side of the square network input in pixels. */
    constexpr std::int64_t K_NETWORK_SIDE = 8;

    /** @brief Holds the side of the grid the one head publishes. */
    constexpr std::int64_t K_GRID_SIDE = 4;

    /** @brief Holds the classes of the head. */
    constexpr std::int64_t K_CLASSES = 2;

    /** @brief Holds the channels of the head: two anchors of 5 + K_CLASSES entries. */
    constexpr std::int64_t K_HEAD_CHANNELS = 14;

    /** @brief Holds the object slots of one image, M. */
    constexpr std::int64_t K_SLOTS = 2;

    /** @brief Holds the batches of one epoch of the dataset. */
    constexpr std::size_t K_BATCHES = 3;

    /** @brief Holds the rate the optimizer is made with, which no schedule below gives. */
    constexpr double K_MADE_RATE = 0.2;

    /** @brief Seeds the input images. */
    constexpr std::uint64_t K_INPUT_SEED = 20261011ull;

    /**
     * @brief Holds the absolute Bounds the error of a rate that is one product of two doubles: 16
     *        times the double unit roundoff, the smallest power of two not tighter than the earlier
     *        1e-15.
     */
    constexpr double K_RATE_TOLERANCE = 16.0 * TestSupport::unit_roundoff<double>();

    /** @brief Returns a rate of 0.1 that halves from update 2 and again from update 5. */
    Optim::StepSchedule make_halving_schedule()
    {
        Optim::StepSchedule schedule;
        schedule.base_rate = 0.1;
        schedule.steps = {2, 5};
        schedule.scales = {0.5, 0.5};
        return schedule;
    }

    /** @brief Provides an engine, a one-head model with its step, and datasets of truths. */
    class Medium_AnchorTrainingLoop : public SaTest::EngineTest
    {
        protected:
            /** @brief Builds the model, both graphs, the optimizer and the step. */
            void SetUp() override
            {
                SaTest::EngineTest::SetUp();
                const Shape batch_shape{K_BATCH, K_NETWORK_SIDE, K_NETWORK_SIDE, 3};

                model_.emplace(Shape{K_NETWORK_SIDE, K_NETWORK_SIDE, 3});
                NN::Conv2d head = NN::Conv2d::same_padded(3, K_HEAD_CHANNELS, 3, 2);
                head.use_bias = true;
                SA_ASSERT_OK_AND_ASSIGN(const NN::NodeRef published,
                                        model_->add("head", std::move(head), model_->input()));
                SA_EXPECT_OK(model_->output("head", published));

                Vision::Detect::Anchor::AnchorLayout layout;
                layout.anchors = {{0.25f, 0.25f}, {0.75f, 0.75f}};
                layout.head_anchors = {{0, 1}};
                std::vector<AnchorHead> heads(1);
                heads[0].output = "head";
                heads[0].shape = {K_BATCH, K_GRID_SIDE, K_GRID_SIDE};
                heads[0].options.num_classes = K_CLASSES;
                SA_ASSERT_OK_AND_ASSIGN(
                    const AnchorObjective objective,
                    AnchorObjective::make({K_NETWORK_SIDE, K_NETWORK_SIDE}, std::move(layout),
                                          std::move(heads)));

                SA_ASSERT_OK_AND_ASSIGN(
                    built_, Train::build_training_graph(*model_, objective, batch_shape));
                SA_ASSERT_OK_AND_ASSIGN(state_, NN::ModelState::create(*engine, *model_));

                training_pool_ = std::make_unique<TensorPool>(*engine);
                SA_ASSERT_OK_AND_ASSIGN(
                    std::vector<Optim::ParameterSlot> slots,
                    Train::bind_parameters(backend(), built_, *state_, *training_pool_));

                // The last weight stays drawn, so the head starts away from zero.
                NN::InitPolicy policy;
                policy.zero_final_layer = false;
                SA_EXPECT_OK(NN::initialize(backend(), *state_, policy));

                SA_ASSERT_OK_AND_ASSIGN(
                    std::vector<Train::BufferUpdateSlot> updates,
                    Train::bind_buffer_updates(built_.updates, *state_, *training_pool_));

                Optim::SGDOptions options;
                options.learning_rate = K_MADE_RATE;
                SA_ASSERT_OK_AND_ASSIGN(optimizer_, Optim::SGD::make(backend(), slots, options));
                SA_ASSERT_OK_AND_ASSIGN(
                    step_, AnchorTrainingStep::make(backend(), objective, built_, *training_pool_,
                                                    *optimizer_, std::move(updates)));
            }

            /** @brief Releases what holds tensors of the engine before the engine goes. */
            void TearDown() override
            {
                step_.reset();
                optimizer_.reset();
                training_pool_.reset();
                state_.reset();
                SaTest::EngineTest::TearDown();
            }

            /**
             * @brief Returns a dataset of @p batches batches of @p rows seeded images each.
             * @param targets The roles every batch carries; the three truth roles get the
             *                values above when they are the roles of describe_truth_roles().
             */
            Data::MaterialisedDataset make_dataset(
                std::size_t batches, std::int64_t rows,
                const std::vector<Data::TargetDescription>& targets)
            {
                return make_truth_dataset(*engine, batches, rows, targets, K_NETWORK_SIDE,
                                          K_INPUT_SEED, K_BATCH);
            }

            /** @brief Returns the three truth roles of K_SLOTS slots over K_CLASSES classes. */
            static std::vector<Data::TargetDescription> truth_roles()
            {
                Result<std::vector<Data::TargetDescription>> described =
                    Vision::Training::describe_truth_roles(K_SLOTS, K_CLASSES);
                EXPECT_TRUE(described.status().is_ok());
                return std::move(described).value();
            }

            /** @brief Holds the one-head model. */
            std::optional<NN::ModelGraph> model_;

            /** @brief Holds the training graph. */
            Train::TrainingGraph built_;

            /** @brief Holds the one shared state. */
            std::optional<NN::ModelState> state_;

            /** @brief Holds the training values. */
            std::unique_ptr<TensorPool> training_pool_;

            /** @brief Holds the plain SGD the step updates with. */
            std::unique_ptr<Optim::SGD> optimizer_;

            /** @brief Holds the step the loop drives. */
            std::unique_ptr<AnchorTrainingStep> step_;
    };

    /** @brief Returns the rate of each update in @p seen. */
    std::vector<double> rates_of(const std::vector<AnchorProgress>& seen)
    {
        std::vector<double> rates;
        for (const AnchorProgress& progress : seen)
            rates.push_back(progress.rate);

        return rates;
    }

    /** @brief Returns the epoch of each update in @p seen. */
    std::vector<std::int64_t> epochs_of(const std::vector<AnchorProgress>& seen)
    {
        std::vector<std::int64_t> epochs;
        for (const AnchorProgress& progress : seen)
            epochs.push_back(progress.epoch);

        return epochs;
    }

    /** @brief Returns the batch of each update in @p seen. */
    std::vector<std::size_t> batches_of(const std::vector<AnchorProgress>& seen)
    {
        std::vector<std::size_t> batches;
        for (const AnchorProgress& progress : seen)
            batches.push_back(progress.batch);

        return batches;
    }

    /** @brief Returns the iteration number of each update in @p seen. */
    std::vector<std::int64_t> iterations_of(const std::vector<AnchorProgress>& seen)
    {
        std::vector<std::int64_t> iterations;
        for (const AnchorProgress& progress : seen)
            iterations.push_back(progress.iteration);

        return iterations;
    }

    /** @brief Expects each rate of @p actual within K_RATE_TOLERANCE of the one of @p expected. */
    void expect_rates_near(const std::vector<double>& actual, const std::vector<double>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i)
            EXPECT_NEAR(actual[i], expected[i], K_RATE_TOLERANCE) << "update " << i;
    }
} // namespace

/** @brief Tests that each update takes the schedule's rate at its number, across epochs. */
TEST_F(Medium_AnchorTrainingLoop, EachUpdateTakesTheRateOfItsIteration)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset dataset = make_dataset(K_BATCHES, K_BATCH, truth_roles());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::RateSchedule> schedule,
                            Optim::make_rate_schedule(make_halving_schedule()));

    std::vector<AnchorProgress> seen;
    AnchorLoopOptions options;
    options.epochs = 2;
    options.schedule = schedule.get();
    options.on_update = [&seen](const AnchorProgress& progress) { seen.push_back(progress); };

    SA_ASSERT_OK_AND_ASSIGN(const AnchorRunReport report,
                            run_anchor_training(*step_, dataset, options));

    EXPECT_EQ(epochs_of(seen), (std::vector<std::int64_t>{1, 1, 1, 2, 2, 2}));
    EXPECT_EQ(batches_of(seen), (std::vector<std::size_t>{0, 1, 2, 0, 1, 2}));
    EXPECT_EQ(iterations_of(seen), (std::vector<std::int64_t>{1, 2, 3, 4, 5, 6}));
    expect_rates_near(rates_of(seen), {0.1, 0.05, 0.05, 0.05, 0.025, 0.025});

    EXPECT_EQ(report.updates, 6u);
    EXPECT_NEAR(report.last_rate, 0.025, K_RATE_TOLERANCE);
    EXPECT_NEAR(optimizer_->learning_rate(), 0.025, K_RATE_TOLERANCE);
    EXPECT_EQ(report.first.total, seen.front().cost.total);
    EXPECT_EQ(report.last.total, seen.back().cost.total);
    EXPECT_EQ(optimizer_->step_count(), 6u);
    EXPECT_EQ(step_->training().step().compile_count(), 1u);
}

/** @brief Tests that a cosine schedule drives the rate of each update of an anchor run. */
TEST_F(Medium_AnchorTrainingLoop, ACosineScheduleSetsTheRateOfEachUpdate)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset dataset = make_dataset(K_BATCHES, K_BATCH, truth_roles());

    Optim::CosineSchedule cosine;
    cosine.base_rate = 0.1;
    cosine.total_iterations = 6;
    cosine.final_rate = 0.01;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::RateSchedule> schedule,
                            Optim::make_rate_schedule(cosine));

    std::vector<AnchorProgress> seen;
    AnchorLoopOptions options;
    options.epochs = 2;
    options.schedule = schedule.get();
    options.on_update = [&seen](const AnchorProgress& progress) { seen.push_back(progress); };

    SA_ASSERT_OK_AND_ASSIGN(const AnchorRunReport report,
                            run_anchor_training(*step_, dataset, options));

    EXPECT_EQ(seen.size(), 6u);
    expect_rates_near(rates_of(seen), {cosine.rate_at(1), cosine.rate_at(2), cosine.rate_at(3),
                                       cosine.rate_at(4), cosine.rate_at(5), cosine.rate_at(6)});
    EXPECT_DOUBLE_EQ(report.last_rate, cosine.rate_at(6));
}

/** @brief Tests that a run without a schedule leaves the optimizer's rate as it was made. */
TEST_F(Medium_AnchorTrainingLoop, ARunWithoutAScheduleKeepsTheOptimizersRate)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset dataset = make_dataset(K_BATCHES, K_BATCH, truth_roles());

    SA_ASSERT_OK_AND_ASSIGN(const AnchorRunReport report,
                            run_anchor_training(*step_, dataset));

    EXPECT_EQ(report.updates, K_BATCHES);
    EXPECT_NEAR(report.last_rate, K_MADE_RATE, K_RATE_TOLERANCE);
    EXPECT_NEAR(optimizer_->learning_rate(), K_MADE_RATE, K_RATE_TOLERANCE);
}

/** @brief Tests that a refused dataset runs no update; check_detection_run owns the reasons. */
TEST_F(Medium_AnchorTrainingLoop, ADatasetTheStepCannotReadIsRefusedBeforeAnyUpdate)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset other_batch =
        make_dataset(K_BATCHES, K_BATCH + 1, truth_roles());

    EXPECT_FALSE(run_anchor_training(*step_, other_batch).has_value());

    EXPECT_EQ(optimizer_->step_count(), 0u);
    EXPECT_EQ(step_->run_count(), 0u);
}

/** @brief Tests that a dataset whose input the step was not compiled for is refused. */
TEST_F(Medium_AnchorTrainingLoop, ADatasetOfAnotherInputSizeIsRefusedNamingTheInput)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset larger = make_truth_dataset(
        *engine, K_BATCHES, K_BATCH, truth_roles(), K_NETWORK_SIDE * 2, K_INPUT_SEED, K_BATCH);

    SA_EXPECT_FAILURE(run_anchor_training(*step_, larger), StatusCode::Incompatible,
                      "publishes its input as", "the step was compiled for");

    EXPECT_EQ(optimizer_->step_count(), 0u);
    EXPECT_EQ(step_->run_count(), 0u);
}

/** @brief Tests that refused options run no update; check_detection_run owns the reasons. */
TEST_F(Medium_AnchorTrainingLoop, OptionsARunCannotUseAreRefused)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset dataset = make_dataset(K_BATCHES, K_BATCH, truth_roles());
    AnchorLoopOptions no_epoch;
    no_epoch.epochs = 0;

    EXPECT_FALSE(run_anchor_training(*step_, dataset, no_epoch).has_value());

    EXPECT_EQ(optimizer_->step_count(), 0u);
    EXPECT_EQ(step_->run_count(), 0u);
}

/** @brief Tests that a run goes on at the epoch index and the batch its options state. */
TEST_F(Medium_AnchorTrainingLoop, ARunStartsAtTheEpochAndTheBatchItsOptionsState)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset held = make_dataset(K_BATCHES, K_BATCH, truth_roles());
    const EpochRecorder dataset(held);

    std::vector<AnchorProgress> seen;
    AnchorLoopOptions options;
    options.epochs = 2;
    options.first_epoch = 3;
    options.first_batch = 2;
    options.on_update = [&seen](const AnchorProgress& progress) { seen.push_back(progress); };

    SA_ASSERT_OK_AND_ASSIGN(const AnchorRunReport report,
                            run_anchor_training(*step_, dataset, options));

    // The first pass reads its last batch alone; the second reads all three.
    EXPECT_EQ(report.updates, 1u + K_BATCHES);
    EXPECT_EQ(dataset.epochs(), (std::vector<std::int64_t>{3, 4}));
    ASSERT_EQ(seen.size(), 1u + K_BATCHES);
    EXPECT_EQ(seen[0].epoch, 1);
    EXPECT_EQ(seen[0].batch, 2u);
    EXPECT_EQ(seen[1].epoch, 2);
    EXPECT_EQ(seen[1].batch, 0u);
}

/** @brief Tests that a start the dataset lacks runs no update; check_detection_run owns why. */
TEST_F(Medium_AnchorTrainingLoop, AStartTheDatasetLacksIsRefused)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset dataset = make_dataset(K_BATCHES, K_BATCH, truth_roles());
    AnchorLoopOptions past_the_end;
    past_the_end.first_batch = K_BATCHES;

    EXPECT_FALSE(run_anchor_training(*step_, dataset, past_the_end).has_value());

    EXPECT_EQ(optimizer_->step_count(), 0u);
    EXPECT_EQ(step_->run_count(), 0u);
}

/** @brief Tests that a restored count is the count of both parts, and counts on. */
TEST_F(Medium_AnchorTrainingLoop, ARestoredRunCountIsTheCountOfBothParts)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset dataset = make_dataset(K_BATCHES, K_BATCH, truth_roles());

    EXPECT_EQ(step_->run_count(), 0u);
    SA_EXPECT_OK(step_->restore_run_count(4));
    EXPECT_EQ(step_->run_count(), 4u);
    EXPECT_EQ(step_->training().lead()->run_count(), 4u);

    SA_EXPECT_OK(run_anchor_training(*step_, dataset));
    EXPECT_EQ(step_->run_count(), 4u + K_BATCHES);
    EXPECT_EQ(step_->training().lead()->run_count(), 4u + K_BATCHES);
}

/** @brief Tests that a count below the current run is refused, naming the run. */
TEST_F(Medium_AnchorTrainingLoop, ACountBelowTheCurrentRunIsRefused)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset dataset = make_dataset(K_BATCHES, K_BATCH, truth_roles());
    SA_EXPECT_OK(step_->restore_run_count(4));
    SA_EXPECT_OK(run_anchor_training(*step_, dataset));

    SA_EXPECT_FAILURE(step_->restore_run_count(1), StatusCode::InvalidDescription,
                      "before its first run", "run 7");
}

/** @brief Tests that a callback that throws ends the run as a failure after its update. */
TEST_F(Medium_AnchorTrainingLoop, ACallbackThatThrowsEndsTheRunAsAFailure)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset dataset = make_dataset(K_BATCHES, K_BATCH, truth_roles());

    AnchorLoopOptions options;
    options.on_update = [](const AnchorProgress&) { throw std::runtime_error("stop here"); };

    const Result<AnchorRunReport> report = run_anchor_training(*step_, dataset, options);

    EXPECT_FALSE(report.status().is_ok());
    EXPECT_NE(report.status().message().find("stop here"), std::string::npos);
    EXPECT_EQ(optimizer_->step_count(), 1u);
}

/** @brief Tests that the hook after an update sees every update of the run. */
TEST_F(Medium_AnchorTrainingLoop, TheHookAfterAnUpdateSeesEveryUpdate)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset dataset = make_dataset(K_BATCHES, K_BATCH, truth_roles());

    std::vector<AnchorProgress> seen;
    AnchorLoopOptions options;
    options.epochs = 2;
    options.after_update = [&seen](const AnchorProgress& progress)
    {
        seen.push_back(progress);
        return Status();
    };

    SA_ASSERT_OK_AND_ASSIGN(const AnchorRunReport report,
                            run_anchor_training(*step_, dataset, options));

    EXPECT_EQ(seen.size(), report.updates);
    EXPECT_EQ(epochs_of(seen), (std::vector<std::int64_t>{1, 1, 1, 2, 2, 2}));
}

/** @brief Tests that a failed hook ends the run with its status after that update. */
TEST_F(Medium_AnchorTrainingLoop, AFailedHookEndsTheRunWithItsStatus)
{
    ASSERT_NE(step_, nullptr);
    const Data::MaterialisedDataset dataset = make_dataset(K_BATCHES, K_BATCH, truth_roles());

    AnchorLoopOptions options;
    options.after_update = [](const AnchorProgress&) -> Status
    {
        SA_FAIL_IF(true, StatusCode::InvalidFile, "the write after the update failed");
        return Status();
    };

    SA_EXPECT_FAILURE(run_anchor_training(*step_, dataset, options), StatusCode::InvalidFile,
                      "the write after the update");
    EXPECT_EQ(optimizer_->step_count(), 1u);
}
