/**************************************************************************/
/* test_training_run.cpp                                                  */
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
 * @file test_training_run.cpp
 * @brief Tests the run table of training_run: the row a task picks, the fallback, and a
 *        classification run.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include "inference_run.hpp"
#include "run_lifecycle.hpp"
#include "run_start.hpp"
#include "trainer_run.hpp"
#include "training_run.hpp"
#include "validation_pass.hpp"
#include <SushiAI/classifier_objective/classifier_objective.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/run_checkpoint.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/scratch_files/scratch_file.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_graph.hpp>

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    class Medium_TrainingRun : public SaTest::EngineTest {};

    using MLP = NN::Sequential<NN::Linear, NN::ReLU, NN::Linear>;

    constexpr int64_t K_BATCH = 8;

    constexpr int64_t K_FEATURES = 6;

    constexpr int64_t K_CLASSES = 4;

    constexpr int64_t K_BATCHES = 8;

    /** @brief Holds the epochs of the classification run. */
    constexpr std::int64_t K_EPOCHS = 2;

    /** @brief Holds the compile count the stub of a row reports. */
    constexpr std::size_t K_ROW_COUNT = 7;

    /** @brief Holds the compile count the stub of the fallback reports. */
    constexpr std::size_t K_FALLBACK_COUNT = 9;

    /**
     * @struct Pieces
     * @brief Holds what `sushiai train` builds before a run, over one engine.
     */
    struct Pieces
    {
        /** @brief Builds the pool on @p engine; make_pieces() fills the rest. */
        explicit Pieces(SushiBLAS::Engine& engine) : pool(engine)
        {

        }

        /** @brief The model the graph is traced from. */
        MLP model = MLP(NN::Linear{K_FEATURES, 12}, NN::ReLU{}, NN::Linear{12, K_CLASSES});

        /** @brief The training graph of the model. */
        std::optional<Train::TrainingGraph> built;

        /** @brief The parameters of the model. */
        std::optional<NN::ModelState> state;

        /** @brief The pool the graph's tensors live in. */
        Graph::TensorPool pool;

        /** @brief The objective the graph was traced with. */
        std::optional<Train::CrossEntropyObjective> objective;

        /** @brief The optimizer over the parameters of the state. */
        std::unique_ptr<Optim::Optimizer> optimizer;

        /** @brief The batches of one epoch. */
        std::unique_ptr<Data::SyntheticClassification> dataset;

        /** @brief The training file; a test sets the keys it needs. */
        Config::TrainSpec spec;

        /** @brief The context a run of a domain reads; the fallback run reads none of it. */
        Train::ObjectiveContext given;
    };

    /**
     * @brief Builds the pieces of a classification run with initialised parameters.
     * @return The pieces, or the first failure of a trace, a bind, the optimizer or the data.
     */
    Result<std::unique_ptr<Pieces>> make_pieces(SushiAI::ExecutionBackend& backend)
    {
        SushiBLAS::Engine& engine = backend.engine();
        std::unique_ptr<Pieces> pieces = std::make_unique<Pieces>(engine);

        SA_TRY_ASSIGN(Train::TrainingGraph built,
                      Train::build_classifier(pieces->model, K_BATCH, K_FEATURES, K_CLASSES));
        pieces->built.emplace(std::move(built));

        SA_TRY_ASSIGN(NN::ModelState state, NN::ModelState::create(engine, pieces->model));
        pieces->state.emplace(std::move(state));

        SA_TRY_ASSIGN(std::vector<Optim::ParameterSlot> slots,
                      Train::bind_parameters(backend, *pieces->built, *pieces->state,
                                             pieces->pool));
        SA_TRY(NN::initialize(backend, *pieces->state));

        Optim::SGDOptions options;
        options.learning_rate = 0.1;
        SA_TRY_ASSIGN(std::unique_ptr<Optim::SGD> optimizer,
                      Optim::SGD::make(backend, std::move(slots), options));
        pieces->optimizer = std::move(optimizer);
        pieces->objective.emplace(SaTest::classifier_objective(*pieces->built));

        Data::SyntheticOptions data;
        data.batch_size = K_BATCH;
        data.batches = K_BATCHES;
        data.features = K_FEATURES;
        data.classes = K_CLASSES;
        SA_TRY_ASSIGN(pieces->dataset, Data::SyntheticClassification::make(backend, data));

        pieces->spec.epochs = K_EPOCHS;
        return std::move(pieces);
    }

    /** @brief Returns the run `sushiai train` would hand to the table for @p pieces. */
    Apps::PreparedRun prepare(Pieces& pieces)
    {
        return Apps::PreparedRun{
            pieces.spec,       *pieces.dataset, pieces.given,
            *pieces.objective, *pieces.built,  *pieces.state,   pieces.pool,
            *pieces.optimizer, {},             nullptr,
        };
    }

    /** @brief Stands for the run of a row; reports K_ROW_COUNT and trains nothing. */
    Result<Apps::RunSummary> run_of_a_row(SushiAI::ExecutionBackend&, Apps::PreparedRun&)
    {
        Apps::RunSummary summary;
        summary.compile_count = K_ROW_COUNT;
        return summary;
    }

    /** @brief Stands for the validation of the fallback run; builds no pass. */
    Result<std::unique_ptr<Apps::ValidationPass>> pass_of_the_fallback(
        const Apps::ValidationContext&)
    {
        return std::unique_ptr<Apps::ValidationPass>();
    }

    /** @brief Stands for the fallback run; reports K_FALLBACK_COUNT and trains nothing. */
    Result<Apps::RunSummary> run_of_the_fallback(SushiAI::ExecutionBackend&, Apps::PreparedRun&)
    {
        Apps::RunSummary summary;
        summary.compile_count = K_FALLBACK_COUNT;
        return summary;
    }

    /** @brief Returns the number after each "loss " of @p text, in order. */
    std::vector<double> losses_of(const std::string& text)
    {
        const std::string key = "loss ";
        std::vector<double> losses;
        for (std::size_t at = text.find(key); at != std::string::npos; at = text.find(key, at))
        {
            at += key.size();
            losses.push_back(std::strtod(text.c_str() + at, nullptr));
        }

        return losses;
    }

    /**
     * @struct RunCase
     * @brief Holds the pieces of a run and the run `sushiai train` would hand to the table.
     */
    struct RunCase
    {
        /** @brief The pieces the run is made of. */
        std::unique_ptr<Pieces> pieces;

        /** @brief The run over the pieces. */
        std::optional<Apps::PreparedRun> prepared;
    };

    /** @brief Builds the run case on @p engine, or returns the first failure of its pieces. */
    Result<std::unique_ptr<RunCase>> make_case(SushiAI::ExecutionBackend& backend)
    {
        std::unique_ptr<RunCase> made = std::make_unique<RunCase>();
        SA_TRY_ASSIGN(made->pieces, make_pieces(backend));
        made->prepared.emplace(prepare(*made->pieces));
        return std::move(made);
    }

    /**
     * @struct ClassificationRun
     * @brief Holds the pieces, the summary and the printed text of a run through the fallback.
     */
    struct ClassificationRun
    {
        /** @brief The pieces the run trained. */
        std::unique_ptr<Pieces> pieces;

        /** @brief What the fallback run returned. */
        Result<Apps::RunSummary> summary;

        /** @brief What the run wrote to standard output. */
        std::string printed;
    };

    /**
     * @brief Trains a classification run through the fallback of the run table on @p engine.
     * @param accumulation The batches the file asks one update to read.
     */
    ClassificationRun run_classification(SushiAI::ExecutionBackend& backend,
                                         std::int64_t accumulation = 1)
    {
        std::unique_ptr<Pieces> pieces = make_pieces(backend).value();
        pieces->spec.grad_accum_steps = accumulation;
        Apps::PreparedRun prepared = prepare(*pieces);
        Apps::RunRegistry registry;
        SA_EXPECT_OK(Apps::register_runs(registry));

        testing::internal::CaptureStdout();
        Result<Apps::RunSummary> summary =
            Apps::run_training(registry, "cross_entropy", backend, prepared);
        std::string printed = testing::internal::GetCapturedStdout();
        return ClassificationRun{std::move(pieces), std::move(summary), std::move(printed)};
    }

} // namespace

/** @brief Tests that a second row for one task type is refused as already registered. */
TEST(Small_TrainingRun, ASecondRowForOneTypeIsRefused)
{
    Apps::RunRegistry registry;
    SA_EXPECT_OK(registry.add(Apps::RunEntry{"anchor", &run_of_a_row}));

    SA_EXPECT_FAILURE(registry.add(Apps::RunEntry{"anchor", &run_of_the_fallback}),
                      StatusCode::InvalidDescription, "'anchor'", "already registered");
}

/** @brief Tests that a run of a task type with a row runs that row. */
TEST_F(Medium_TrainingRun, ARunRunsTheRowOfItsType)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RunCase> made, make_case(backend()));
    Apps::RunRegistry registry;
    SA_EXPECT_OK(registry.add(Apps::RunEntry{"anchor", &run_of_a_row}));
    SA_EXPECT_OK(registry.set_fallback(&run_of_the_fallback));

    SA_ASSERT_OK_AND_ASSIGN(const Apps::RunSummary of_row,
                            Apps::run_training(registry, "anchor", backend(), *made->prepared));

    EXPECT_EQ(of_row.compile_count, K_ROW_COUNT);
}

/** @brief Tests that a run of a task type with no row runs the fallback. */
TEST_F(Medium_TrainingRun, ARunOfAnotherTypeRunsTheFallback)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RunCase> made, make_case(backend()));
    Apps::RunRegistry registry;
    SA_EXPECT_OK(registry.add(Apps::RunEntry{"anchor", &run_of_a_row}));
    SA_EXPECT_OK(registry.set_fallback(&run_of_the_fallback));

    SA_ASSERT_OK_AND_ASSIGN(const Apps::RunSummary of_fallback,
                            Apps::run_training(registry, "cross_entropy", backend(), *made->prepared));

    EXPECT_EQ(of_fallback.compile_count, K_FALLBACK_COUNT);
}

/** @brief Tests that a type validates as its row does, and another type as the fallback does. */
TEST(Small_TrainingRun, AValidationFormIsThatOfTheRunOfTheType)
{
    Apps::RunRegistry registry;
    SA_EXPECT_OK(registry.add(Apps::RunEntry{"anchor", &run_of_a_row}));
    EXPECT_EQ(registry.validation_of("cross_entropy"), nullptr);
    SA_EXPECT_OK(registry.set_fallback(&run_of_the_fallback,
                                       Apps::ValidationForm{nullptr, &pass_of_the_fallback}));

    const Apps::ValidationForm* const of_row = registry.validation_of("anchor");
    const Apps::ValidationForm* const of_fallback = registry.validation_of("cross_entropy");

    ASSERT_NE(of_row, nullptr);
    ASSERT_NE(of_fallback, nullptr);
    EXPECT_EQ(of_row->make, nullptr);
    EXPECT_EQ(of_fallback->make, &pass_of_the_fallback);
}

/** @brief Tests that an unknown type without a fallback is refused, naming the known type. */
TEST_F(Medium_TrainingRun, AnUnknownTypeWithoutAFallbackIsRefusedNamingTheKnownOne)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RunCase> made, make_case(backend()));
    Apps::RunRegistry registry;
    SA_EXPECT_OK(registry.add(Apps::RunEntry{"anchor", &run_of_a_row}));

    SA_EXPECT_FAILURE(Apps::run_training(registry, "cross_entropy", backend(), *made->prepared),
                      StatusCode::InvalidDescription, "'cross_entropy'", "'anchor'");
}

/** @brief Tests that the fallback run compiles once and takes every step of its epochs. */
TEST_F(Medium_TrainingRun, AClassificationRunCompilesOnceAndTakesEveryStep)
{
    const ClassificationRun run = run_classification(backend());

    SA_EXPECT_OK(run.summary);
    ASSERT_TRUE(run.summary.has_value());
    EXPECT_EQ(run.summary.value().compile_count, 1u);
    EXPECT_EQ(run.pieces->optimizer->step_count(),
              static_cast<std::uint64_t>(K_EPOCHS * K_BATCHES));
}

/** @brief Tests that a run of three batches per update takes three updates in an epoch of eight. */
TEST_F(Medium_TrainingRun, AnAccumulatingRunUpdatesOncePerRunOfBatchesAndAtTheEndOfAnEpoch)
{
    const ClassificationRun run = run_classification(backend(), 3);

    SA_EXPECT_OK(run.summary);
    ASSERT_TRUE(run.summary.has_value());
    EXPECT_EQ(run.summary.value().compile_count, 1u);
    EXPECT_EQ(run.pieces->optimizer->step_count(), static_cast<std::uint64_t>(K_EPOCHS * 3));
}

/** @brief Tests that a run that updates in every batch refuses several batches per update. */
TEST_F(Medium_TrainingRun, ARunThatUpdatesInEveryBatchRefusesAnAccumulation)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RunCase> made, make_case(backend()));
    made->pieces->spec.grad_accum_steps = 4;

    SA_EXPECT_FAILURE(Apps::check_update_per_batch(*made->prepared),
                      StatusCode::InvalidDescription, "'grad_accum_steps'", "4 batches");
}

/** @brief Tests that a run that asks for one batch per update passes the same check. */
TEST_F(Medium_TrainingRun, ARunOfOneBatchPerUpdatePassesTheCheck)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RunCase> made, make_case(backend()));

    SA_EXPECT_OK(Apps::check_update_per_batch(*made->prepared));
}

/** @brief Tests that a run without a lifecycle passes the check of a run that serves none. */
TEST_F(Medium_TrainingRun, ARunWithoutALifecyclePassesTheCheck)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RunCase> made, make_case(backend()));

    SA_EXPECT_OK(Apps::check_no_lifecycle(*made->prepared, "a run on a cluster"));
}

/** @brief Tests that a run that serves no lifecycle refuses one, naming itself and the keys. */
TEST_F(Medium_TrainingRun, ARunThatServesNoLifecycleRefusesOne)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RunCase> made, make_case(backend()));
    Config::TrainSpec guarded;
    guarded.spike_guard = SaTest::require_value(Config::parse_json("{}", "<test>"));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::RunLifecycle> lifecycle,
                            Apps::RunLifecycle::make(guarded, {}, {}));
    made->prepared->lifecycle = lifecycle.get();

    SA_EXPECT_FAILURE(Apps::check_no_lifecycle(*made->prepared, "a run on a cluster"),
                      StatusCode::Unsupported, "a run on a cluster", "'validation'",
                      "'early_stopping'", "'checkpoint_policy'", "'spike_guard'",
                      "'metric_sinks'");
}

/** @brief Tests that a run its lifecycle ended early stands behind the epochs it ran. */
TEST_F(Medium_TrainingRun, ARunEndedEarlyStandsBehindTheEpochsItRan)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<RunCase> made, make_case(backend()));
    made->prepared->start.epoch = 3;

    const IO::RunProgress progress = Apps::finished_progress(*made->prepared, 17, 1);

    EXPECT_EQ(progress.epoch, 4u);
    EXPECT_EQ(progress.batch, 0u);
    EXPECT_EQ(progress.step_runs, 17u);
}

/** @brief Tests that the fallback run prints a loss that falls from its first epoch to its last. */
TEST_F(Medium_TrainingRun, AClassificationRunPrintsAFallingLoss)
{
    const ClassificationRun run = run_classification(backend());

    // The run prints the loss of the last batch of the first and of the last epoch.
    const std::vector<double> losses = losses_of(run.printed);
    ASSERT_EQ(losses.size(), static_cast<std::size_t>(K_EPOCHS)) << run.printed;
    EXPECT_LT(losses.back(), losses.front()) << run.printed;
}

namespace
{
    /** @brief Holds the schedule of a run of 3 epochs of 4 batches that asks for @p every. */
    Apps::CheckpointSchedule schedule_asking(Config::CheckpointUnit unit, std::int64_t count)
    {
        Apps::CheckpointSchedule schedule;
        schedule.every.unit = unit;
        schedule.every.count = count;
        schedule.epochs = 3;
        schedule.batches = 4;
        schedule.start.seed = 7;
        return schedule;
    }
} // namespace

/** @brief Tests that a file without checkpoint_every is never due. */
TEST(Small_CheckpointSchedule, AFileThatAsksForNoCheckpointIsNeverDue)
{
    const Apps::CheckpointSchedule schedule = schedule_asking(Config::CheckpointUnit::None, 0);

    EXPECT_FALSE(Apps::progress_to_checkpoint(schedule, Apps::UpdateAt{1, 1, 2}, 2).has_value());
}

/** @brief Tests that batches counts every update of the run and names the batch that comes next. */
TEST(Small_CheckpointSchedule, BatchesIsDueAfterEveryCountthUpdateAndNamesTheNextBatch)
{
    const Apps::CheckpointSchedule schedule = schedule_asking(Config::CheckpointUnit::Batches, 5);

    const std::optional<IO::RunProgress> due =
        Apps::progress_to_checkpoint(schedule, Apps::UpdateAt{2, 0, 5}, 5);

    ASSERT_TRUE(due.has_value());
    EXPECT_EQ(due->seed, 7u);
    EXPECT_EQ(due->step_runs, 5u);
    EXPECT_EQ(due->epoch, 1u);
    EXPECT_EQ(due->batch, 1u);
}

/** @brief Tests that batches is not due between two counts. */
TEST(Small_CheckpointSchedule, BatchesIsNotDueBetweenTwoCounts)
{
    const Apps::CheckpointSchedule schedule = schedule_asking(Config::CheckpointUnit::Batches, 5);

    EXPECT_FALSE(Apps::progress_to_checkpoint(schedule, Apps::UpdateAt{2, 1, 6}, 6).has_value());
}

/** @brief Tests that a count that lands on the end of an epoch goes on at batch 0 of the next. */
TEST(Small_CheckpointSchedule, ACountOnTheEndOfAnEpochGoesOnAtTheNextEpoch)
{
    const Apps::CheckpointSchedule schedule = schedule_asking(Config::CheckpointUnit::Batches, 4);

    const std::optional<IO::RunProgress> due =
        Apps::progress_to_checkpoint(schedule, Apps::UpdateAt{1, 3, 4}, 4);

    ASSERT_TRUE(due.has_value());
    EXPECT_EQ(due->epoch, 1u);
    EXPECT_EQ(due->batch, 0u);
}

/** @brief Tests that epochs is due after the last batch of every count-th epoch only. */
TEST(Small_CheckpointSchedule, EpochsIsDueAfterTheLastBatchOfEveryCountthEpoch)
{
    const Apps::CheckpointSchedule schedule = schedule_asking(Config::CheckpointUnit::Epochs, 2);

    EXPECT_FALSE(Apps::progress_to_checkpoint(schedule, Apps::UpdateAt{1, 3, 4}, 4).has_value());
    EXPECT_FALSE(Apps::progress_to_checkpoint(schedule, Apps::UpdateAt{2, 2, 7}, 7).has_value());
    const std::optional<IO::RunProgress> due =
        Apps::progress_to_checkpoint(schedule, Apps::UpdateAt{2, 3, 8}, 8);
    ASSERT_TRUE(due.has_value());
    EXPECT_EQ(due->epoch, 2u);
    EXPECT_EQ(due->batch, 0u);
}

/** @brief Tests that the last update of the run is never due, since the run writes its own end. */
TEST(Small_CheckpointSchedule, TheLastUpdateOfTheRunIsNeverDue)
{
    const Apps::CheckpointSchedule schedule = schedule_asking(Config::CheckpointUnit::Batches, 1);

    EXPECT_FALSE(Apps::progress_to_checkpoint(schedule, Apps::UpdateAt{3, 3, 12}, 12).has_value());
}

/** @brief Tests that a resumed run names the epoch and the batch of the data, not of the run. */
TEST(Small_CheckpointSchedule, AResumedRunNamesTheEpochAndTheBatchOfTheData)
{
    Apps::CheckpointSchedule schedule = schedule_asking(Config::CheckpointUnit::Batches, 2);
    schedule.start.epoch = 4;

    const std::optional<IO::RunProgress> due =
        Apps::progress_to_checkpoint(schedule, Apps::UpdateAt{1, 1, 2}, 2);

    ASSERT_TRUE(due.has_value());
    EXPECT_EQ(due->epoch, 4u);
    EXPECT_EQ(due->batch, 2u);
}
