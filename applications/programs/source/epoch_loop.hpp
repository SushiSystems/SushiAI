/**************************************************************************/
/* epoch_loop.hpp                                                         */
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
 * @file epoch_loop.hpp
 * @brief Declares run_epochs, the epoch, schedule and report loop of the training runs.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

#include "training_run.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Holds how many epochs pass between two progress lines. */
        inline constexpr std::int64_t K_REPORT_INTERVAL = 5;

        /** @brief Returns whether epoch @p epoch of @p epochs prints a progress line. */
        [[nodiscard]] constexpr bool is_reported_epoch(std::int64_t epoch,
                                                       std::int64_t epochs) noexcept
        {
            return epoch == 1 || epoch % K_REPORT_INTERVAL == 0 || epoch == epochs;
        }

        /**
         * @struct EpochSteps
         * @brief Holds what one run does at each point of the loop run_epochs() drives.
         */
        struct EpochSteps
        {
            /** @brief Enters an epoch index of the data; empty for a run that reads none. */
            std::function<void(std::int64_t epoch_index)> enter_epoch;

            /** @brief Sets the scheduled rate before the first batch of each update, if set. */
            std::function<void()> set_rate;

            /** @brief Runs the step of a batch; it updates unless apply_update is set. */
            std::function<Status(std::size_t batch_index)> run_step;

            /** @brief Applies the update of the batches run; empty when run_step does. */
            std::function<Status()> apply_update;

            /** @brief Prints the progress line of an epoch, as epoch of epochs. */
            std::function<void(std::int64_t epoch, std::int64_t epochs)> report;

            /** @brief Runs after each update, where a checkpoint may be due; empty runs nothing. */
            std::function<Status(const UpdateAt& at)> after_update;

            /**
             * @brief Ends an epoch behind its progress line and returns whether the run goes
             *        on; empty goes on. It is given the last update of the epoch.
             */
            std::function<Result<bool>(const UpdateAt& at)> after_epoch;
        };

        /**
         * @struct EpochPlan
         * @brief Holds where a run starts and how many epochs and batches it covers.
         */
        struct EpochPlan
        {
            std::int64_t epochs = 0;      /**< How many epochs to run. */
            std::int64_t first_epoch = 0; /**< The epoch index of the data the run enters first. */
            std::size_t first_batch = 0;  /**< The batch the first epoch starts at. */
            std::size_t batches = 0;      /**< The batches of one epoch. */
            std::size_t accumulation = 1; /**< The batches one update reads at most. */
            std::int64_t from_epoch = 1;  /**< The first epoch this loop runs, from 1. */
            std::int64_t to_epoch = 0;    /**< The last epoch it runs; 0 runs to epochs. */
            std::int64_t updates_before = 0; /**< The updates finished before from_epoch. */
        };

        /**
         * @struct LoopEnd
         * @brief Holds where a loop stood when it ended.
         */
        struct LoopEnd
        {
            std::int64_t epochs = 0;    /**< The epochs the loop ran to their end. */
            std::size_t next_batch = 0; /**< The batch a loop that went on would read next. */
            bool interrupted = false;   /**< Whether a stop request ended the loop. */
            bool ended = false;         /**< Whether after_epoch ended the run. */
            std::int64_t updates = 0;   /**< The updates finished, updates_before included. */
        };

        /**
         * @brief Runs the epochs of @p plan, calling @p steps at each point of the loop.
         * @param plan Its accumulation is positive; above 1 asks for steps.apply_update.
         * @param steps Its run_step and report are set.
         * @param stop Asked once behind each update; a request ends the loop there, or behind
         *        the end of the epoch when the update closed one. Null never ends the loop.
         * @return Where the loop ended, or the first failure of a call.
         */
        [[nodiscard]] Result<LoopEnd> run_epoch_loop(const EpochPlan& plan,
                                                     const EpochSteps& steps,
                                                     const StopRequest* stop = nullptr);

        /**
         * @brief Runs every epoch of @p run from the batch its start names, setting the
         *        scheduled rate before each update and reporting as is_reported_epoch() says.
         * @param steps Its run_step and report are set; its set_rate is replaced by the
         *        run's schedule.
         * @return What run_epoch_loop() returns over the "grad_accum_steps" and the stop
         *         request of @p run.
         */
        [[nodiscard]] Result<LoopEnd> run_epochs(const PreparedRun& run,
                                                 const EpochSteps& steps);

        /**
         * @brief Returns where @p run stands behind @p end.
         * @param step_runs The run count of the training step after the last update.
         * @return The seed the run started with, and the epoch and the batch it reads next.
         */
        [[nodiscard]] IO::RunProgress progress_behind(const PreparedRun& run,
                                                      std::size_t step_runs,
                                                      const LoopEnd& end) noexcept;

    } // namespace Apps
} // namespace SushiAI
