/**************************************************************************/
/* test_trainer_sweep_step.cpp                                            */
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
 * @file test_trainer_sweep_step.cpp
 * @brief Tests TrainerSweepStep and the curve of a finder over it against a sweep run by hand.
 * @author Mustafa Garip
 * @see tests/layers/train/test_trainer_sweep_step.md
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/classifier_objective/classifier_objective.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/test_environment.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/lr_finder.hpp>
#include <SushiAI/train/rate_sweep.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/trainer_sweep_step.hpp>
#include <SushiAI/train/training_graph.hpp>

using namespace SushiAI;
using Train::TrainerSweepStep;

namespace SaTest = SushiAI::Test;

namespace
{
    using MLP = NN::Sequential<NN::Linear, NN::ReLU, NN::Linear>;

    constexpr int64_t K_BATCH = 8;
    constexpr int64_t K_FEATURES = 6;
    constexpr int64_t K_HIDDEN = 12;
    constexpr int64_t K_CLASSES = 4;
    constexpr int64_t K_BATCHES = 4;
    constexpr std::uint64_t K_DATA_SEED = 0x5EED'F1AD'0001ull;

    /** @brief Holds the rate the optimizer of a run is made with; no sweep rate equals it. */
    constexpr double K_OWN_RATE = 0.046875;

    /** @brief Holds the five rates of hand_sweep(), 2^-12 to 2^-4, worked by hand. */
    const std::vector<double> K_HAND_RATES = {0.000244140625, 0.0009765625, 0.00390625, 0.015625,
                                              0.0625};

    /** @brief Returns the sweep whose rates are K_HAND_RATES, which no loss ends early. */
    Train::RateSweepOptions hand_sweep()
    {
        Train::RateSweepOptions options;
        options.min_rate = 0.000244140625;
        options.max_rate = 0.0625;
        options.steps = 5;
        options.stop_factor = 1e30;
        return options;
    }

    /**
     * @class SweptRun
     * @brief Owns a fresh engine, the classifier on it, an SGD, a trainer and the data, so two
     *        runs start from the same weights and draw the same batches.
     */
    class SweptRun
    {
        public:
            /** @brief Makes the engine, its backend and the pool over it. */
            SweptRun() : backend(SaTest::TestEnvironment::runtime(), engine), pool(engine)
            {

            }

            /**
             * @brief Builds everything of the run.
             * @param accumulation The batches the trainer sums into one update.
             */
            [[nodiscard]] Status prepare(std::size_t accumulation)
            {
                SA_TRY_ASSIGN(built,
                              Train::build_classifier(model, K_BATCH, K_FEATURES, K_CLASSES));
                SA_TRY_ASSIGN(state, NN::ModelState::create(engine, model));
                SA_TRY_ASSIGN(slots, Train::bind_parameters(backend, built, *state, pool));
                SA_TRY(NN::initialize(backend, *state));

                Optim::SGDOptions sgd;
                sgd.learning_rate = K_OWN_RATE;
                sgd.momentum = 0.5;
                SA_TRY_ASSIGN(optimizer, Optim::SGD::make(backend, slots, sgd));

                Data::SyntheticOptions data;
                data.batch_size = K_BATCH;
                data.batches = K_BATCHES;
                data.features = K_FEATURES;
                data.classes = K_CLASSES;
                data.seed = K_DATA_SEED;
                SA_TRY_ASSIGN(dataset, Data::SyntheticClassification::make(backend, data));

                Train::TrainerOptions options;
                options.track_metrics = false;
                options.accumulation_steps = accumulation;
                objective.emplace(SaTest::classifier_objective(built));
                SA_TRY_ASSIGN(trainer, Train::Trainer::make(backend, built, pool, *objective,
                                                            *optimizer, options));
                return Status();
            }

            /** @brief Reads batch @p index and runs it through the trainer. */
            [[nodiscard]] Result<double> run_batch(std::size_t index)
            {
                Data::Batch batch;
                SA_TRY(dataset->read(index, batch));
                SA_TRY_ASSIGN(const Train::StepMetrics metrics, trainer->run_step(batch));
                return metrics.loss;
            }

            /** @brief Returns the parameters of the model, as a finder restores them. */
            [[nodiscard]] std::vector<SushiBLAS::Tensor> parameters() const
            {
                std::vector<SushiBLAS::Tensor> tensors;

                for (const Optim::ParameterSlot& slot : slots)
                    tensors.push_back(slot.parameter);

                return tensors;
            }

            SushiBLAS::Engine engine{SaTest::TestEnvironment::runtime()}; /**< The device state. */
            SushiAI::RuntimeExecutionBackend backend;                     /**< Runs the steps. */
            MLP model{NN::Linear{K_FEATURES, K_HIDDEN}, NN::ReLU{},
                      NN::Linear{K_HIDDEN, K_CLASSES}};                   /**< The classifier. */
            Train::TrainingGraph built;                                   /**< Its graph. */
            std::optional<NN::ModelState> state;                          /**< Its parameters. */
            Graph::TensorPool pool;                                       /**< The step's values. */
            std::vector<Optim::ParameterSlot> slots;                      /**< With gradients. */
            std::unique_ptr<Optim::SGD> optimizer;                        /**< The optimizer. */
            std::unique_ptr<Data::SyntheticClassification> dataset;       /**< Four batches. */
            std::optional<Train::CrossEntropyObjective> objective;        /**< The objective. */
            std::unique_ptr<Train::Trainer> trainer;                      /**< The trainer. */
    };

    /** @brief Returns a run prepared with @p accumulation batches per update. */
    std::unique_ptr<SweptRun> make_run(std::size_t accumulation = 1)
    {
        std::unique_ptr<SweptRun> run = std::make_unique<SweptRun>();
        const Status prepared = run->prepare(accumulation);
        EXPECT_TRUE(SaTest::status_is_ok(prepared));
        return run;
    }

    /**
     * @brief Runs one batch at each of @p rates on @p run, batch i modulo the batch count at
     *        rate i and a new epoch at every first batch, as a sweep written out by hand.
     * @return The loss of every step.
     */
    std::vector<double> sweep_by_hand(SweptRun& run, const std::vector<double>& rates)
    {
        const std::size_t batches = static_cast<std::size_t>(K_BATCHES);
        std::vector<double> losses;

        for (std::size_t index = 0; index < rates.size(); ++index)
        {
            if (index % batches == 0)
                Data::begin_epoch(*run.dataset, static_cast<std::int64_t>(index / batches));

            run.optimizer->set_learning_rate(rates[index]);
            losses.push_back(SaTest::require_value(run.run_batch(index % batches)));
        }

        return losses;
    }

    /** @brief Returns the loss of every point of @p curve, in order. */
    std::vector<double> losses_of(const Train::SweepCurve& curve)
    {
        std::vector<double> losses;

        for (const Train::SweepPoint& point : curve.points)
            losses.push_back(point.loss);

        return losses;
    }

    /** @brief Expects the rate of every point of @p curve within four ulps of @p rates. */
    void expect_rates(const Train::SweepCurve& curve, const std::vector<double>& rates)
    {
        ASSERT_EQ(curve.points.size(), rates.size());

        for (std::size_t index = 0; index < rates.size(); ++index)
            EXPECT_DOUBLE_EQ(curve.points[index].rate, rates[index]) << "at step " << index;
    }

    /** @brief A dataset of the shapes of the runs with no batch in it. */
    class NoBatches final : public Data::Dataset
    {
        public:
            /** @brief Describes the label target the classifier reads. */
            NoBatches()
                : targets_{Data::TargetDescription{std::string(Data::K_ROLE_LABELS), Shape{},
                                                   DType::Int32, K_CLASSES}}
            {

            }

            int64_t batch_size() const noexcept override { return K_BATCH; }
            Shape sample_shape() const override { return Shape{K_FEATURES}; }
            const std::vector<Data::TargetDescription>& targets() const noexcept override
            {
                return targets_;
            }
            std::size_t batch_count() const noexcept override { return 0; }
            std::string_view name() const noexcept override { return "no-batches"; }

            /** @brief Stops the process: the dataset holds no batch to read. */
            [[nodiscard]] Status read(std::size_t index, Data::Batch&) const override
            {
                SA_FATAL_IF(true, "Batch {} is out of range; the dataset has 0", index);
                return Status();
            }

            /** @brief Stops the process: the dataset holds no batch to read. */
            [[nodiscard]] Status read_rows(std::size_t index, Data::RowRange,
                                           Data::Batch&) const override
            {
                SA_FATAL_IF(true, "Batch {} is out of range; the dataset has 0", index);
                return Status();
            }

        private:
            std::vector<Data::TargetDescription> targets_; /**< The one label target. */
    };
} // namespace

/** @brief Tests that the curve a finder measures equals the losses of a sweep run by hand. */
TEST(Medium_TrainerSweepStep, TheCurveOfAFinderEqualsASweepRunByHand)
{
    const std::unique_ptr<SweptRun> found = make_run();
    const std::unique_ptr<SweptRun> by_hand = make_run();
    SA_ASSERT_OK_AND_ASSIGN(TrainerSweepStep step,
                            TrainerSweepStep::make(*found->trainer, *found->optimizer,
                                                   *found->dataset));
    SA_ASSERT_OK_AND_ASSIGN(const Train::LRFinder finder, Train::LRFinder::make(hand_sweep()));
    const std::vector<SushiBLAS::Tensor> state = found->parameters();

    SA_ASSERT_OK_AND_ASSIGN(
        const Train::SweepCurve curve,
        finder.run(*found->optimizer, step,
                   SushiRuntime::span<const SushiBLAS::Tensor>(state.data(), state.size()),
                   SushiRuntime::span<Optim::RunStateKeeper* const>()));
    const std::vector<double> expected = sweep_by_hand(*by_hand, K_HAND_RATES);

    expect_rates(curve, K_HAND_RATES);
    EXPECT_EQ(losses_of(curve), expected);
    EXPECT_FALSE(curve.ended_early);
    EXPECT_EQ(found->trainer->compile_count(), 1u);
}

/** @brief Tests that a model swept by a finder trains on as one that was never swept. */
TEST(Medium_TrainerSweepStep, ARunBehindAFinderTrainsAsOneThatWasNeverSwept)
{
    const std::unique_ptr<SweptRun> swept = make_run();
    const std::unique_ptr<SweptRun> fresh = make_run();
    SA_ASSERT_OK_AND_ASSIGN(TrainerSweepStep step,
                            TrainerSweepStep::make(*swept->trainer, *swept->optimizer,
                                                   *swept->dataset));
    SA_ASSERT_OK_AND_ASSIGN(const Train::LRFinder finder, Train::LRFinder::make(hand_sweep()));
    const std::vector<SushiBLAS::Tensor> state = swept->parameters();
    SA_ASSERT_OK_AND_ASSIGN(
        const Train::SweepCurve curve,
        finder.run(*swept->optimizer, step,
                   SushiRuntime::span<const SushiBLAS::Tensor>(state.data(), state.size()),
                   SushiRuntime::span<Optim::RunStateKeeper* const>()));

    const std::vector<double> behind = sweep_by_hand(*swept, {K_OWN_RATE, K_OWN_RATE});
    const std::vector<double> never = sweep_by_hand(*fresh, {K_OWN_RATE, K_OWN_RATE});

    EXPECT_EQ(curve.points.size(), 5u);
    EXPECT_EQ(swept->optimizer->learning_rate(), K_OWN_RATE);
    EXPECT_EQ(behind, never);
}

/** @brief Tests that a step sets the rate it is given and takes one update over one batch. */
TEST(Medium_TrainerSweepStep, AStepSetsItsRateAndTakesOneUpdate)
{
    const std::unique_ptr<SweptRun> run = make_run();
    SA_ASSERT_OK_AND_ASSIGN(TrainerSweepStep step,
                            TrainerSweepStep::make(*run->trainer, *run->optimizer,
                                                   *run->dataset));

    SA_EXPECT_OK(step.run(0.25));

    EXPECT_EQ(run->optimizer->learning_rate(), 0.25);
    EXPECT_EQ(run->trainer->step_count(), 1u);
    EXPECT_EQ(run->optimizer->step_count(), 1u);
}

/** @brief Tests that a step of an accumulating trainer runs its batches and then its update. */
TEST(Medium_TrainerSweepStep, AStepOfAnAccumulatingTrainerRunsItsBatchesAndThenItsUpdate)
{
    const std::unique_ptr<SweptRun> stepped = make_run(2);
    const std::unique_ptr<SweptRun> by_hand = make_run(2);
    SA_ASSERT_OK_AND_ASSIGN(TrainerSweepStep step,
                            TrainerSweepStep::make(*stepped->trainer, *stepped->optimizer,
                                                   *stepped->dataset));

    SA_ASSERT_OK_AND_ASSIGN(const double first, step.run(0.0625));
    SA_ASSERT_OK_AND_ASSIGN(const double second, step.run(0.03125));

    Data::begin_epoch(*by_hand->dataset, 0);
    by_hand->optimizer->set_learning_rate(0.0625);
    SA_ASSERT_OK_AND_ASSIGN(const double loss_0, by_hand->run_batch(0));
    SA_ASSERT_OK_AND_ASSIGN(const double loss_1, by_hand->run_batch(1));
    SA_EXPECT_OK(by_hand->trainer->apply_update());
    by_hand->optimizer->set_learning_rate(0.03125);
    SA_ASSERT_OK_AND_ASSIGN(const double loss_2, by_hand->run_batch(2));
    SA_ASSERT_OK_AND_ASSIGN(const double loss_3, by_hand->run_batch(3));
    SA_EXPECT_OK(by_hand->trainer->apply_update());

    EXPECT_EQ(first, (loss_0 + loss_1) / 2.0);
    EXPECT_EQ(second, (loss_2 + loss_3) / 2.0);
    EXPECT_EQ(stepped->trainer->pending_batches(), 0u);
    EXPECT_EQ(stepped->trainer->step_count(), 4u);
    EXPECT_EQ(stepped->optimizer->step_count(), 2u);
}

/** @brief Tests that a dataset without batches is refused by name. */
TEST(Medium_TrainerSweepStep, ADatasetWithoutBatchesIsRefused)
{
    const std::unique_ptr<SweptRun> run = make_run();
    const NoBatches empty;

    SA_EXPECT_FAILURE(TrainerSweepStep::make(*run->trainer, *run->optimizer, empty),
                      StatusCode::InvalidDescription, "'no-batches'", "holds none");
}
