/**************************************************************************/
/* test_micro_batch_step.cpp                                              */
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
 * @file test_micro_batch_step.cpp
 * @brief Tests MicroBatchStep: batches that sum their gradients and the update of their mean.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/optim/adamw.hpp>
#include <SushiAI/optim/loss_scaler.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/seeded_noise/host_noise.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/micro_batch_step.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/train/training_step.hpp>
#include <SushiAI/train/update_plan.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using Train::MicroBatchStep;
using Train::TrainingStep;
using Train::MicroBatchStepOptions;

namespace
{
    /** @brief Names the classifier every case compiles. */
    using MLP = NN::Sequential<NN::Linear, NN::ReLU, NN::Linear>;

    /** @brief Input features of the classifier. */
    constexpr std::int64_t K_FEATURES = 6;

    /** @brief Hidden units of the classifier. */
    constexpr std::int64_t K_HIDDEN = 8;

    /** @brief Classes the classifier ends in. */
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Rows of the data every case reads from. */
    constexpr std::int64_t K_ROWS = 32;

    /** @brief Rows of one batch of a step that sums. */
    constexpr std::int64_t K_BATCH_ROWS = 8;

    /** @brief Seeds the inputs of the data. */
    constexpr std::uint64_t K_INPUT_SEED = 0x4D42'5354'4550'0001ull;

    /** @brief Seeds the starting parameters; slot i reads the stream of this seed plus i. */
    constexpr std::uint64_t K_PARAMETER_SEED = 0x4D42'5354'4550'1000ull;

    /**
     * @brief Bounds the difference of two float32 parameters of order one that sum the same 32
     *        rows in two orders: 256 unit roundoffs, 32 per sum through three chained products.
     */
    constexpr double K_SUM_ORDER_TOLERANCE = 256.0 * TestSupport::unit_roundoff<float>();

    /** @brief Returns the inputs of every row of the data, row after row. */
    std::vector<double> all_inputs()
    {
        SaTest::HostNoise noise(K_INPUT_SEED);
        std::vector<double> values(static_cast<std::size_t>(K_ROWS * K_FEATURES));
        noise.fill(values, 1.0);
        return values;
    }

    /** @brief Returns the one-hot targets of every row; row r is of class r modulo three. */
    std::vector<double> all_targets()
    {
        std::vector<double> values(static_cast<std::size_t>(K_ROWS * K_CLASSES), 0.0);
        for (std::int64_t row = 0; row < K_ROWS; ++row)
            values[static_cast<std::size_t>(row * K_CLASSES + row % K_CLASSES)] = 1.0;
        return values;
    }

    /** @brief Returns @p count rows of @p width values from row @p first of @p values. */
    std::vector<double> rows_of(const std::vector<double>& values, std::int64_t first,
                                std::int64_t count, std::int64_t width)
    {
        const auto begin = values.begin() + static_cast<std::ptrdiff_t>(first * width);
        return std::vector<double>(begin, begin + static_cast<std::ptrdiff_t>(count * width));
    }

    /** @brief Returns the two groups of every case: the first layer and the last. */
    std::vector<Optim::ParameterGroup> two_groups()
    {
        Optim::ParameterGroup first;
        first.weight_decay = 0.05;
        first.override_decay = true;
        Optim::ParameterGroup last;
        last.lr_scale = 0.25;
        return {first, last};
    }

    /** @brief Returns the options of a scaler that doubles its scale after every clean step. */
    Optim::LossScaleOptions growing_scale()
    {
        Optim::LossScaleOptions options;
        options.growth_interval = 1;
        return options;
    }

    /** @brief Holds a classifier traced for one batch size, with an SGD over two groups. */
    struct Classifier
    {
        /**
         * @brief Traces at @p batch_rows rows, binds, writes the starting parameters and
         *        builds the optimizer; sets @c ready on success.
         * @param loss_scaling Whether the graph has a loss scale and the optimizer a scaler.
         */
        void prepare(SushiAI::ExecutionBackend& backend, std::int64_t batch_rows,
                     bool loss_scaling)
        {
            rows = batch_rows;
            SA_ASSERT_OK_AND_ASSIGN(
                built, Train::build_classifier(model, rows, K_FEATURES, K_CLASSES,
                                               DType::Float32, Graph::FusionOptions{}, nullptr,
                                               loss_scaling));
            SA_ASSERT_OK_AND_ASSIGN(state, NN::ModelState::create(backend.engine(), model));
            pool = std::make_unique<Graph::TensorPool>(backend.engine());
            SA_ASSERT_OK_AND_ASSIGN(slots, Train::bind_parameters(backend, built, *state, *pool));
            write_start();

            Optim::SGDOptions options;
            options.learning_rate = 0.1;
            options.momentum = 0.9;
            options.weight_decay = 0.01;
            SA_ASSERT_OK_AND_ASSIGN(optimizer,
                                    Optim::SGD::make(backend, slots, options, two_groups()));
            if (loss_scaling)
            {
                SA_ASSERT_OK_AND_ASSIGN(
                    scaler, Optim::LossScaler::make(backend.engine(),
                                                    pool->tensor(built.loss_scale), slots.size(),
                                                    growing_scale()));
                SA_EXPECT_OK(optimizer->set_loss_scaler(scaler.get()));
            }
            ready = true;
        }

        /**
         * @brief Traces the model of @p primary again at @p batch_rows rows and binds the
         *        graph to the parameters and gradients of @p primary; sets @c ready on success.
         */
        void share(SushiAI::ExecutionBackend& backend, Classifier& primary,
                   std::int64_t batch_rows)
        {
            rows = batch_rows;
            SA_ASSERT_OK_AND_ASSIGN(
                built, Train::build_classifier(primary.model, rows, K_FEATURES, K_CLASSES,
                                               DType::Float32, Graph::FusionOptions{}, nullptr,
                                               false));
            pool = std::make_unique<Graph::TensorPool>(backend.engine());
            const Status bound = Train::bind_shared_parameters(
                backend, built, *primary.state, *pool, primary.built, *primary.pool);
            SA_EXPECT_OK(bound);
            ready = bound.is_ok();
        }

        /** @brief Writes seeded values into every parameter and names the group of its slot. */
        void write_start()
        {
            for (std::size_t i = 0; i < slots.size(); ++i)
            {
                SaTest::HostNoise noise(K_PARAMETER_SEED + i);
                std::vector<double> values(
                    static_cast<std::size_t>(slots[i].parameter.num_elements));
                noise.fill(values, 0.5);
                SaTest::write_tensor(slots[i].parameter, values);
                slots[i].group_id = slots[i].name.rfind("0.", 0) == 0 ? 0u : 1u;
            }
        }

        /** @brief Writes the rows from @p first on into the input and target leaves. */
        void feed(std::int64_t first)
        {
            SaTest::write_tensor(pool->tensor(built.spec.inputs),
                                 rows_of(all_inputs(), first, rows, K_FEATURES));
            SaTest::write_tensor(pool->tensor(built.spec.targets),
                                 rows_of(all_targets(), first, rows, K_CLASSES));
        }

        /** @brief Returns every parameter, slot after slot, as the device holds them. */
        std::vector<double> parameters() const
        {
            std::vector<double> values;
            for (const Optim::ParameterSlot& slot : slots)
            {
                const std::vector<double> read = SaTest::read_tensor(slot.parameter);
                values.insert(values.end(), read.begin(), read.end());
            }
            return values;
        }

        MLP model{NN::Linear{K_FEATURES, K_HIDDEN}, NN::ReLU{},
                  NN::Linear{K_HIDDEN, K_CLASSES}}; /**< @brief Holds the classifier. */
        std::int64_t rows = 0;                      /**< @brief Holds the rows of a batch. */
        Train::TrainingGraph built;                 /**< @brief Holds its training graph. */
        std::optional<NN::ModelState> state;        /**< @brief Holds its parameters. */
        std::unique_ptr<Graph::TensorPool> pool;    /**< @brief Holds the step's values. */
        std::vector<Optim::ParameterSlot> slots;    /**< @brief Pairs parameters and gradients. */
        std::unique_ptr<Optim::SGD> optimizer;      /**< @brief Updates the two groups. */
        std::unique_ptr<Optim::LossScaler> scaler;  /**< @brief Scales the loss, when asked. */
        bool ready = false;                         /**< @brief Holds whether prepare() ended. */
    };

    /** @brief Returns a micro-batch step over @p classifier. */
    std::unique_ptr<MicroBatchStep> make_step(SushiAI::ExecutionBackend& backend,
                                              Classifier& classifier,
                                              MicroBatchStepOptions options = {})
    {
        return SaTest::require_value(MicroBatchStep::make(
            backend, classifier.built.graph, *classifier.pool, *classifier.optimizer, {},
            options));
    }

    /** @brief Feeds and runs @p count batches of @p classifier from row @p first on. */
    void run_batches(MicroBatchStep& step, Classifier& classifier, std::int64_t first,
                     std::int64_t count)
    {
        for (std::int64_t batch = 0; batch < count; ++batch)
        {
            classifier.feed(first + batch * classifier.rows);
            SA_EXPECT_OK(step.run());
        }
    }

    /** @brief Feeds and runs @p count steps of a step that updates in every run. */
    void run_steps(TrainingStep& step, Classifier& classifier, std::int64_t count)
    {
        for (std::int64_t index = 0; index < count; ++index)
        {
            classifier.feed(index * classifier.rows);
            SA_EXPECT_OK(step.run());
        }
    }

    /** @brief Returns a matcher for parameters within the tolerance of two sum orders. */
    auto matches(const std::vector<double>& expected)
    {
        return ::testing::Pointwise(::testing::DoubleNear(K_SUM_ORDER_TOLERANCE), expected);
    }

    /** @brief Records nothing and counts the replays of the step that holds it. */
    class ReplayCounter final : public Graph::StepRecorder
    {
        public:
            /** @brief Records no task. */
            Result<std::size_t> record_into_step(const Graph::StepRecording&) override
            {
                return std::size_t{0};
            }

            /** @brief Counts a replay that finished. */
            void after_replay() override
            {
                ++replays;
            }

            int replays = 0; /**< @brief The replays that finished. */
    };

    /** @brief Provides the engine each case compiles its steps on. */
    class Medium_MicroBatchStep : public SaTest::EngineTest
    {

    };
} // namespace

/** @brief Tests that four batches of eight rows update as one batch of thirty-two does. */
TEST_F(Medium_MicroBatchStep, FourBatchesOfEightMatchOneBatchOfThirtyTwo)
{
    Classifier whole;
    whole.prepare(backend(), K_ROWS, false);
    ASSERT_TRUE(whole.ready);
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<TrainingStep> reference,
        TrainingStep::make(backend(), whole.built.graph, *whole.pool, *whole.optimizer, {}));
    run_steps(*reference, whole, 1);
    Classifier summed;
    summed.prepare(backend(), K_BATCH_ROWS, false);
    ASSERT_TRUE(summed.ready);
    const std::unique_ptr<MicroBatchStep> step = make_step(backend(), summed);

    run_batches(*step, summed, 0, 4);
    SA_EXPECT_OK(step->update());

    EXPECT_THAT(summed.parameters(), matches(whole.parameters()));
}

/** @brief Tests that two steps summing into one plan update once, as one batch of 32 does. */
TEST_F(Medium_MicroBatchStep, TwoStepsOfOnePlanUpdateAsOneBatch)
{
    Classifier whole;
    whole.prepare(backend(), K_ROWS, false);
    ASSERT_TRUE(whole.ready);
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<TrainingStep> reference,
        TrainingStep::make(backend(), whole.built.graph, *whole.pool, *whole.optimizer, {}));
    run_steps(*reference, whole, 1);

    Classifier first;
    first.prepare(backend(), K_BATCH_ROWS, false);
    ASSERT_TRUE(first.ready);
    Classifier second;
    second.share(backend(), first, K_BATCH_ROWS);
    ASSERT_TRUE(second.ready);
    MicroBatchStepOptions options;
    SA_ASSERT_OK_AND_ASSIGN(options.update,
                            Train::UpdatePlan::make(backend(), first.built.graph, *first.pool,
                                                    *first.optimizer));
    const std::unique_ptr<MicroBatchStep> step = make_step(backend(), first, options);
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<MicroBatchStep> shared,
        MicroBatchStep::make(backend(), second.built.graph, *second.pool, *first.optimizer, {},
                             options));

    run_batches(*step, first, 0, 2);
    run_batches(*shared, second, 2 * K_BATCH_ROWS, 2);
    SA_EXPECT_OK(step->update());

    EXPECT_THAT(first.parameters(), matches(whole.parameters()));
    SA_EXPECT_FAILURE(shared->update(), StatusCode::InvalidDescription,
                      "No batch has run since the last update");
}

/** @brief Tests that the batches after a scale has grown are scaled by the new scale. */
TEST_F(Medium_MicroBatchStep, AScaleThatGrewIsTheScaleOfTheNextBatches)
{
    Classifier whole;
    whole.prepare(backend(), 2 * K_BATCH_ROWS, true);
    ASSERT_TRUE(whole.ready);
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<TrainingStep> reference,
        TrainingStep::make(backend(), whole.built.graph, *whole.pool, *whole.optimizer, {}));
    run_steps(*reference, whole, 2);
    Classifier summed;
    summed.prepare(backend(), K_BATCH_ROWS, true);
    ASSERT_TRUE(summed.ready);
    const std::unique_ptr<MicroBatchStep> step = make_step(backend(), summed);

    run_batches(*step, summed, 0, 2);
    SA_EXPECT_OK(step->update());
    run_batches(*step, summed, 2 * K_BATCH_ROWS, 2);
    SA_EXPECT_OK(step->update());

    ASSERT_EQ(summed.scaler->scale(), 4.0 * Optim::LossScaleOptions{}.initial);
    EXPECT_THAT(summed.parameters(), matches(whole.parameters()));
}

/** @brief Tests that a batch sums its gradients and leaves every parameter as it was. */
TEST_F(Medium_MicroBatchStep, ARunAppliesNoUpdate)
{
    Classifier summed;
    summed.prepare(backend(), K_BATCH_ROWS, false);
    ASSERT_TRUE(summed.ready);
    const std::unique_ptr<MicroBatchStep> step = make_step(backend(), summed);
    const std::vector<double> start = summed.parameters();

    run_batches(*step, summed, 0, 1);

    EXPECT_EQ(summed.parameters(), start);
    EXPECT_EQ(summed.optimizer->step_count(), 0u);
    EXPECT_EQ(step->pending(), 1u);
}

/** @brief Tests that an update counts one step of the optimizer and leaves no batch pending. */
TEST_F(Medium_MicroBatchStep, AnUpdateIsOneStepOfTheOptimizer)
{
    Classifier summed;
    summed.prepare(backend(), K_BATCH_ROWS, false);
    ASSERT_TRUE(summed.ready);
    const std::unique_ptr<MicroBatchStep> step = make_step(backend(), summed);

    run_batches(*step, summed, 0, 3);
    SA_EXPECT_OK(step->update());

    EXPECT_EQ(summed.optimizer->step_count(), 1u);
    EXPECT_EQ(step->pending(), 0u);
}

/** @brief Tests that an update with no batch behind it is refused. */
TEST_F(Medium_MicroBatchStep, AnUpdateBeforeABatchIsRefused)
{
    Classifier summed;
    summed.prepare(backend(), K_BATCH_ROWS, false);
    ASSERT_TRUE(summed.ready);
    const std::unique_ptr<MicroBatchStep> step = make_step(backend(), summed);

    SA_EXPECT_FAILURE(step->update(), StatusCode::InvalidDescription, "No batch has run");
}

/** @brief Tests that both plans compile once, whatever the number of batches and updates. */
TEST_F(Medium_MicroBatchStep, EachPlanCompilesOnce)
{
    Classifier summed;
    summed.prepare(backend(), K_BATCH_ROWS, false);
    ASSERT_TRUE(summed.ready);
    const std::unique_ptr<MicroBatchStep> step = make_step(backend(), summed);

    run_batches(*step, summed, 0, 2);
    SA_EXPECT_OK(step->update());
    run_batches(*step, summed, 2 * K_BATCH_ROWS, 2);
    SA_EXPECT_OK(step->update());

    EXPECT_EQ(step->step().compile_count(), 1u);
    EXPECT_EQ(step->step().run_count(), 4u);
    EXPECT_EQ(step->update_step().compile_count(), 1u);
    EXPECT_EQ(step->update_step().run_count(), 2u);
}

/** @brief Tests that the step of a batch holds no update of the optimizer. */
TEST_F(Medium_MicroBatchStep, TheStepOfABatchHoldsNoUpdate)
{
    Classifier summed;
    summed.prepare(backend(), K_BATCH_ROWS, false);
    ASSERT_TRUE(summed.ready);

    const std::unique_ptr<MicroBatchStep> step = make_step(backend(), summed);

    EXPECT_FALSE(step->optimizer_is_in_plan());
    EXPECT_TRUE(summed.optimizer->is_in_compiled_step());
}

/** @brief Tests that after_update follows the updates and not the batches. */
TEST_F(Medium_MicroBatchStep, AfterUpdateRunsOncePerUpdate)
{
    Classifier summed;
    summed.prepare(backend(), K_BATCH_ROWS, false);
    ASSERT_TRUE(summed.ready);
    ReplayCounter counter;
    MicroBatchStepOptions options;
    options.after_update = &counter;
    const std::unique_ptr<MicroBatchStep> step = make_step(backend(), summed, options);

    run_batches(*step, summed, 0, 3);
    SA_EXPECT_OK(step->update());

    EXPECT_EQ(counter.replays, 1);
}

/** @brief Tests that an optimizer whose update cannot be replayed is refused. */
TEST_F(Medium_MicroBatchStep, AnOptimizerThatIsNotReplayInvariantIsRefused)
{
    Classifier summed;
    summed.prepare(backend(), K_BATCH_ROWS, false);
    ASSERT_TRUE(summed.ready);
    Optim::AdamWOptions adam;
    adam.kernel = Optim::UpdateKernel::Separate;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::AdamW> optimizer,
                            Optim::AdamW::make(backend(), summed.slots, adam, two_groups()));

    SA_EXPECT_FAILURE(MicroBatchStep::make(backend(), summed.built.graph, *summed.pool,
                                           *optimizer, {}),
                      StatusCode::InvalidDescription, "update plan of a micro-batch step",
                      "Fused");
}

/** @brief Tests that the run count of a saved run reaches the plan of a batch. */
TEST_F(Medium_MicroBatchStep, ARestoredRunCountReachesThePlanOfABatch)
{
    Classifier summed;
    summed.prepare(backend(), K_BATCH_ROWS, false);
    ASSERT_TRUE(summed.ready);
    const std::unique_ptr<MicroBatchStep> step = make_step(backend(), summed);
    Train::BatchStep& seen = *step;

    SA_EXPECT_OK(seen.restore_run_count(12));

    EXPECT_EQ(seen.step().run_count(), 12u);
    EXPECT_EQ(step->update_step().run_count(), 0u);
}
