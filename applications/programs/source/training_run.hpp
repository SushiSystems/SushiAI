/**************************************************************************/
/* training_run.hpp                                                       */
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
 * @file training_run.hpp
 * @brief Declares the table of the training runs `sushiai train` picks for an objective.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The run table".
 */

#pragma once

#include <cstddef>
#include <string_view>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/graph/precision.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/io/run_checkpoint.hpp>
#include <SushiAI/io/run_progress.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/rate_schedule.hpp>
#include <SushiAI/optim/sharpness_perturbation.hpp>
#include <SushiAI/train/buffer_update_recorder.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/training_graph.hpp>

#include "validation_form.hpp"

namespace SushiAI
{
    namespace Apps
    {
        class RunLifecycle;
        class StopRequest;

        /** @brief Holds what a step needs to train one run at another input size. */
        struct SizedGraph
        {
            /** @brief What the objective below was built from. */
            Train::ObjectiveContext given;

            /** @brief The objective the graph below was built with. */
            std::unique_ptr<Train::Objective> objective;

            /** @brief The training graph over a batch of the other size. */
            Train::TrainingGraph built;

            /** @brief The pool of the graph, bound to the parameters of the run's state. */
            std::unique_ptr<Graph::TensorPool> pool;

            /** @brief The running-statistic updates of the trace, over the run's buffers. */
            std::vector<Train::BufferUpdateSlot> updates;
        };

        /**
         * @struct PreparedRun
         * @brief Holds what `sushiai train` built before the run starts; a run owns none of it.
         *        The backend the run executes on is not part of it: a run takes it beside the
         *        PreparedRun, so the same object is never named twice.
         */
        struct PreparedRun
        {
            /** @brief The training file: the epochs and the objective's own keys. */
            const Config::TrainSpec& spec;

            /** @brief The batches of one epoch. */
            const Data::Dataset& dataset;

            /** @brief What the objective was built from; a run may build its typed twin. */
            const Train::ObjectiveContext& given;

            /** @brief The objective the training graph was built with. */
            const Train::Objective& objective;

            /** @brief The training graph, bound into @c pool by bind_parameters(). */
            const Train::TrainingGraph& built;

            /** @brief The parameters and buffers of the model, initialised or loaded. */
            NN::ModelState& state;

            /** @brief The pool that holds the tensors of the training graph. */
            Graph::TensorPool& pool;

            /** @brief The optimizer over the parameters of @c state. */
            Optim::Optimizer& optimizer;

            /** @brief The running-statistic updates of the training trace; a run moves them. */
            std::vector<Train::BufferUpdateSlot> updates;

            /** @brief The schedule of the rate; null keeps the optimizer's own rate. */
            const Optim::RateSchedule* schedule;

            /** @brief Where the run starts: its seed, and the place a resumed run goes on at. */
            IO::RunProgress start{};

            /** @brief The precision policy the graph was traced under; null narrows nothing. */
            const Graph::PrecisionPolicy* precision = nullptr;
            /** @brief What a run records behind its update; null records nothing. */
            Graph::StepRecorder* after_update = nullptr;
            /** @brief Trains with SAM, two passes a step; unset runs one pass. */
            std::optional<Optim::SharpnessOptions> sharpness{};
            /** @brief What a checkpoint of the run holds beside the optimizer's state. */
            IO::RunStateKeepers keepers{};

            /**
             * @brief Traces the run's graph at another sample shape and binds it to the run's
             *        state; empty for a run that cannot, which refuses "multi_scale".
             */
            std::function<Result<SizedGraph>(const Shape&)> trace_size{};

            /** @brief What the run does at the end of a step and of an epoch; null nothing. */
            RunLifecycle* lifecycle = nullptr;

            /** @brief What a run asks behind each update whether it ends; null never ends it. */
            const StopRequest* stop = nullptr;

            /** @brief The first epoch of the run this step trains, counted from 1. */
            std::int64_t from_epoch = 1;

            /** @brief The last epoch of the run this step trains; 0 runs to the file's last. */
            std::int64_t to_epoch = 0;

            /** @brief The updates the run has finished before from_epoch. */
            std::int64_t updates_before = 0;
        };

        /**
         * @struct RunSummary
         * @brief Holds what a finished run reports back to the program.
         */
        struct RunSummary
        {
            /** @brief How many times the training step was compiled. */
            std::size_t compile_count = 0;

            /** @brief Where the run stands, as the checkpoint of the run records it. */
            IO::RunProgress progress{};

            /** @brief Whether a stop request ended the run before the epochs of its file. */
            bool interrupted = false;

            /** @brief Whether the run's lifecycle ended it behind an epoch. */
            bool ended_early = false;

            /** @brief The updates the run has finished, those before this step included. */
            std::int64_t updates = 0;
        };

        /**
         * @brief Returns where @p run stands once it has trained @p epochs_run epochs.
         * @param step_runs The run count of the training step after the last update.
         * @param epochs_run The epochs trained: those of the file, or fewer for a run that
         *        its lifecycle ended early.
         * @return The seed the run started with and the first batch of the epoch after it.
         */
        [[nodiscard]] IO::RunProgress finished_progress(const PreparedRun& run,
                                                        std::size_t step_runs,
                                                        std::int64_t epochs_run) noexcept;

        /** @brief Names the update a run has just finished, in the terms of the run. */
        struct UpdateAt
        {
            std::int64_t epoch = 0;   /**< The epoch of this run the update belongs to, from 1. */
            std::size_t batch = 0;    /**< The batch of that epoch the update read. */
            std::int64_t updates = 0; /**< The updates this run has finished, that one included. */
        };

        /** @brief Holds what decides whether a checkpoint is due and where it goes on from. */
        struct CheckpointSchedule
        {
            Config::CheckpointEvery every; /**< What the training file asks for. */
            std::int64_t epochs = 0;       /**< The epochs this run covers. */
            std::size_t batches = 0;       /**< The batches of one epoch. */
            IO::RunProgress start{};       /**< Where this run started: its seed and first epoch. */
        };

        /**
         * @brief Returns the progress a checkpoint after @p at records, when one is due.
         *
         * Due after every count-th update or every count-th epoch, never after the last update of
         * the run, which writes its own. The progress names the epoch and batch read next.
         * @param step_runs The run count of the training step after @p at.
         */
        [[nodiscard]] std::optional<IO::RunProgress> progress_to_checkpoint(
            const CheckpointSchedule& schedule, const UpdateAt& at, std::size_t step_runs) noexcept;

        /**
         * @brief Writes the checkpoint of @p run when one is due after @p at.
         * @param step_runs The run count of the training step after @p at.
         * @return Success, also when none is due; or the failure of the write.
         */
        [[nodiscard]] Status checkpoint_after_update(const PreparedRun& run, const UpdateAt& at,
                                                     std::size_t step_runs);

        /**
         * @brief Checks that @p run asks for one batch per update, for a run that applies its
         *        update in every batch.
         * @return InvalidDescription, with the count, for a "grad_accum_steps" above 1.
         */
        [[nodiscard]] Status check_update_per_batch(const PreparedRun& run);

        /**
         * @brief Checks that @p run has no lifecycle, for a run that cannot serve one.
         * @param runner Names the run at the start of the refusal, "a run on a cluster".
         * @return Unsupported, naming @p runner and the five keys, when it has one.
         */
        [[nodiscard]] Status check_no_lifecycle(const PreparedRun& run, std::string_view runner);

        /**
         * @brief Checks that @p run can start at the batch its start names.
         * @return Incompatible, with the batch and the count, for a batch the data lacks.
         */
        [[nodiscard]] Status check_start_batch(const PreparedRun& run);

        /**
         * @brief Trains the epochs from_epoch to to_epoch of the run and prints their lines.
         * @param backend The backend every step is compiled and run on.
         * @return The summary, or the first failure of a step, a read or a compilation.
         */
        using RunFunction = Result<RunSummary> (*)(ExecutionBackend& backend, PreparedRun& run);

        /**
         * @struct RunEntry
         * @brief One row of a RunRegistry.
         */
        struct RunEntry
        {
            /** @brief The objective "type" whose own step the row drives. */
            std::string_view objective;

            /** @brief What performs the run. */
            RunFunction run;

            /** @brief How the run validates; an empty form is a run that cannot. */
            ValidationForm validation{};

            /** @brief States whether the run trains the sizes "multi_scale" states. */
            bool scales_inputs = false;
        };

        /**
         * @brief Holds the runs `sushiai train` may pick: one row per objective type that
         *        has a step of its own, and the run of every other objective.
         */
        class RunRegistry final
        {
            public:
                /**
                 * @brief Appends a run row.
                 * @param row Its type text must outlive the registry; an empty type or a null
                 *            function is fatal.
                 * @return InvalidDescription when a row holds the type.
                 */
                [[nodiscard]] Status add(const RunEntry& row);

                /** @brief Returns the row of @p objective, or null when none holds it. */
                [[nodiscard]] const RunEntry* find(std::string_view objective) const noexcept;

                /**
                 * @brief Sets the run of every objective type that has no row.
                 * @param run The run; a null function is fatal.
                 * @param validation How the run validates; an empty form is one that cannot.
                 * @return InvalidDescription when a fallback is already set.
                 */
                [[nodiscard]] Status set_fallback(RunFunction run,
                                                  ValidationForm validation = {});

                /** @brief Returns the run set_fallback() was given, or null when none was. */
                [[nodiscard]] RunFunction fallback() const noexcept;

                /**
                 * @brief Returns the validation form of the run of @p objective: its row's, or
                 *        the fallback's.
                 * @return A view the next add() invalidates, or null when no run is set.
                 */
                [[nodiscard]] const ValidationForm* validation_of(
                    std::string_view objective) const noexcept;

                /**
                 * @brief Returns the rows in the order they were added.
                 * @return A view the next add() invalidates.
                 */
                [[nodiscard]] SushiRuntime::span<const RunEntry> rows() const noexcept;

            private:
                /** @brief Holds the rows in insertion order. */
                std::vector<RunEntry> rows_;

                /** @brief Holds the run of an objective type with no row, or null. */
                RunFunction fallback_ = nullptr;

                /** @brief Holds how the fallback run validates. */
                ValidationForm fallback_validation_{};
        };

        /**
         * @brief Performs the run of the row @p objective names, or the fallback run.
         * @return What the run returns; InvalidDescription, naming every objective type
         *         that has a row, when @p objective is no row and no fallback is set.
         */
        [[nodiscard]] Result<RunSummary> run_training(const RunRegistry& registry,
                                                      std::string_view objective,
                                                      ExecutionBackend& backend,
                                                      PreparedRun& run);

    } // namespace Apps
} // namespace SushiAI
