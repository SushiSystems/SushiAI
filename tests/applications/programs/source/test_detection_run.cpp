/**************************************************************************/
/* test_detection_run.cpp                                                 */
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
 * @file test_detection_run.cpp
 * @brief Tests run_detection, the epoch loop of every detection run, over a fake family.
 * @author Mustafa Garip
 */

#include "detection_run.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/scratch_files/scratch_file.hpp>

#include "prepared_run_harness.hpp"
#include "stop_from_ask.hpp"

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace Prepared = SushiAI::Apps::PreparedTest;

namespace
{
    /** @brief Records what run_detection() asks of a family and trains nothing. */
    class RecordingFamily final : public Apps::DetectionFamily
    {
        public:
            /** @brief Stores the input of the data and the batch the family claims. */
            RecordingFamily(Data::InputDescription input, std::int64_t batch) noexcept
                : input_(std::move(input)), batch_(batch)
            {

            }

            /** @brief Returns a subject of two classes over the claimed batch. */
            [[nodiscard]] Vision::Training::DetectionRunSubject subject() const override
            {
                return {"A recorded run", "family was made for", batch_, 2};
            }

            /** @brief Returns the input given. */
            [[nodiscard]] Result<Data::InputDescription> input_description() const override
            {
                return input_;
            }

            /** @brief Records the epoch index and the horizon. */
            void enter_epoch(std::int64_t epoch_index, std::int64_t horizon) noexcept override
            {
                epochs.emplace_back(epoch_index, horizon);
            }

            /** @brief Counts a batch and returns a loss of 1. */
            [[nodiscard]] Result<double> run_batch(
                const Data::Batch&, const Vision::Detect::GroundTruthBatch&) override
            {
                ++runs;
                ++batches;
                return 1.0;
            }

            /** @brief Counts an update applied. */
            [[nodiscard]] Status apply_update() override
            {
                ++updates_applied;
                return Status();
            }

            /** @brief Prints nothing. */
            void print_epoch(std::int64_t, std::int64_t, double) const override
            {

            }

            /** @brief Returns the restored count and the batches behind it. */
            [[nodiscard]] std::size_t run_count() const noexcept override
            {
                return runs;
            }

            /** @brief Stores @p count as the batches run so far. */
            [[nodiscard]] Status restore_run_count(std::size_t count) override
            {
                runs = count;
                return Status();
            }

            /** @brief Returns one compile. */
            [[nodiscard]] Result<std::size_t> compile_count() const override
            {
                return std::size_t{1};
            }

            /** @brief Holds the epoch index and the horizon of every epoch entered. */
            std::vector<std::pair<std::int64_t, std::int64_t>> epochs;

            /** @brief Holds the restored count and the batches behind it. */
            std::size_t runs = 0;

            /** @brief Holds the batches run. */
            std::size_t batches = 0;

            /** @brief Holds the updates applied. */
            std::size_t updates_applied = 0;

        private:
            /** @brief Holds the input the family claims to read. */
            Data::InputDescription input_;

            /** @brief Holds the images per batch the family claims. */
            std::int64_t batch_;
    };

    /** @brief Gives each case an engine and a prepared run of two batches per epoch. */
    class Medium_DetectionRun : public SaTest::EngineTest
    {
        protected:
            /** @brief Builds the harness at a checkpoint @p name, or stops with the refusal. */
            std::unique_ptr<Prepared::RunHarness> harness_of(const SaTest::ScratchFile& file)
            {
                return SaTest::require_value(Prepared::make_run_harness(backend(), file.path()));
            }

            /** @brief Returns a family that reads the data of @p harness at @p batch images. */
            static RecordingFamily family_of(const Prepared::RunHarness& harness,
                                             std::int64_t batch = 2)
            {
                const Data::Dataset& dataset = harness.prepared->dataset;
                return RecordingFamily(
                    Data::InputDescription{dataset.sample_shape(), dataset.sample_dtype()}, batch);
            }
    };
} // namespace

/** @brief Tests that every batch runs and each epoch is entered with the run's horizon. */
TEST_F(Medium_DetectionRun, EveryBatchRunsAndEachEpochIsEnteredWithTheHorizon)
{
    const SaTest::ScratchFile checkpoint("sushiai_detection_run_epochs.sushi");
    const auto harness = harness_of(checkpoint);
    harness->spec.epochs = 2;
    harness->prepared->start.epoch = 3;
    RecordingFamily family = family_of(*harness);

    SA_ASSERT_OK_AND_ASSIGN(const Apps::RunSummary summary,
                            Apps::run_detection(*harness->prepared, family));

    const std::vector<std::pair<std::int64_t, std::int64_t>> wanted = {{3, 5}, {4, 5}};
    EXPECT_EQ(family.epochs, wanted);
    EXPECT_EQ(family.batches, 4u);
    EXPECT_EQ(family.updates_applied, 0u);
    EXPECT_EQ(summary.updates, 4);
    EXPECT_EQ(summary.progress.epoch, 5u);
    EXPECT_EQ(summary.progress.step_runs, 4u);
}

/** @brief Tests that a resumed run restores its run count and reads from its start batch. */
TEST_F(Medium_DetectionRun, AResumedRunRestoresItsCountAndReadsFromItsStartBatch)
{
    const SaTest::ScratchFile checkpoint("sushiai_detection_run_resume.sushi");
    const auto harness = harness_of(checkpoint);
    harness->prepared->start.batch = 1;
    harness->prepared->start.step_runs = 5;
    RecordingFamily family = family_of(*harness);

    SA_ASSERT_OK_AND_ASSIGN(const Apps::RunSummary summary,
                            Apps::run_detection(*harness->prepared, family));

    EXPECT_EQ(family.batches, 1u);
    EXPECT_EQ(summary.progress.step_runs, 6u);
}

/** @brief Tests that several batches per update apply one update for each full cycle. */
TEST_F(Medium_DetectionRun, AccumulationAppliesAnUpdatePerCycle)
{
    const SaTest::ScratchFile checkpoint("sushiai_detection_run_accumulation.sushi");
    const auto harness = harness_of(checkpoint);
    harness->spec.grad_accum_steps = 2;
    RecordingFamily family = family_of(*harness);

    SA_ASSERT_OK_AND_ASSIGN(const Apps::RunSummary summary,
                            Apps::run_detection(*harness->prepared, family));

    EXPECT_EQ(family.batches, 2u);
    EXPECT_EQ(family.updates_applied, 1u);
    EXPECT_EQ(summary.updates, 1);
}

/** @brief Tests that data of another batch than the family's runs no batch. */
TEST_F(Medium_DetectionRun, ARefusedDatasetRunsNoBatch)
{
    const SaTest::ScratchFile checkpoint("sushiai_detection_run_refused.sushi");
    const auto harness = harness_of(checkpoint);
    RecordingFamily family = family_of(*harness, 3);

    SA_EXPECT_FAILURE(Apps::run_detection(*harness->prepared, family), StatusCode::Incompatible,
                      "family was made for 3");
    EXPECT_EQ(family.batches, 0u);
}

/** @brief Tests that a stop request behind an update ends the run at the next batch. */
TEST_F(Medium_DetectionRun, AStopRequestEndsTheRunAsInterrupted)
{
    const SaTest::ScratchFile checkpoint("sushiai_detection_run_stop.sushi");
    const auto harness = harness_of(checkpoint);
    const Apps::StopTest::StopFromAsk stop(1);
    harness->prepared->stop = &stop;
    RecordingFamily family = family_of(*harness);

    SA_ASSERT_OK_AND_ASSIGN(const Apps::RunSummary summary,
                            Apps::run_detection(*harness->prepared, family));

    EXPECT_TRUE(summary.interrupted);
    EXPECT_EQ(family.batches, 1u);
    EXPECT_EQ(summary.progress.batch, 1u);
}
