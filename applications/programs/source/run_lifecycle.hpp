/**************************************************************************/
/* run_lifecycle.hpp                                                      */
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
 * @file run_lifecycle.hpp
 * @brief Declares what a training run does at the end of each step and of each epoch.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The life of a run".
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/train/checkpoint_policy.hpp>
#include <SushiAI/train/early_stopping.hpp>
#include <SushiAI/train/metric_mean.hpp>
#include <SushiAI/train/metric_sink.hpp>
#include <SushiAI/train/run_monitor.hpp>
#include <SushiAI/train/spike_guard.hpp>
#include <SushiAI/train/trainer.hpp>

#include "run_checkpoint_store.hpp"
#include "training_run.hpp"

namespace SushiAI
{
    namespace Apps
    {
        class ValidationPass;

        /**
         * @class RunLifecycle
         * @brief Owns what the keys "early_stopping", "checkpoint_policy", "spike_guard" and
         *        "metric_sinks" of a training file build, and drives them, with the
         *        validation pass, from the steps and the epochs of a run.
         */
        class RunLifecycle final
        {
            public:
                /**
                 * @brief Builds what the four keys of @p spec ask for and opens the sink files.
                 * @param train_metrics The metrics a training step measures.
                 * @param validation_metrics The metrics a validation pass measures.
                 * @return The lifecycle; null for a file with none of the four keys and no
                 *         "validation"; or the first refusal of a key or of a file.
                 */
                [[nodiscard]] static Result<std::unique_ptr<RunLifecycle>> make(
                    const Config::TrainSpec& spec,
                    SushiRuntime::span<const std::string_view> train_metrics,
                    SushiRuntime::span<const std::string_view> validation_metrics);

                RunLifecycle(const RunLifecycle&) = delete;
                RunLifecycle& operator=(const RunLifecycle&) = delete;
                RunLifecycle(RunLifecycle&&) = delete;
                RunLifecycle& operator=(RunLifecycle&&) = delete;
                ~RunLifecycle();

                /**
                 * @brief Appends the early stopping and the checkpoint policy, whose state a
                 *        run checkpoint holds, to @p keepers.
                 * @return Success, or OutOfMemory when the list cannot grow.
                 */
                [[nodiscard]] Status append_keepers(std::vector<Optim::RunStateKeeper*>& keepers);

                /**
                 * @brief Binds the run whose checkpoints are written and its validation pass.
                 * @param run Outlives the lifecycle.
                 * @param validation Null for a file with no "validation".
                 */
                void bind(const PreparedRun& run, ValidationPass* validation) noexcept;

                /**
                 * @brief Takes the metrics of the step of batch @p batch.
                 * @return Success; InvalidDescription, naming the epoch, the batch and the
                 *         loss, once the spike guard has counted its limit of spikes in a row.
                 */
                [[nodiscard]] Status after_step(const Train::StepMetrics& step, std::size_t batch);

                /**
                 * @brief Ends an epoch: validates when due, writes the records and feeds the
                 *        early stopping and the checkpoint policy.
                 * @pre bind() was called and the engine holds no recorded task.
                 * @param step_runs The run count of the training step after @p at.
                 * @return Whether the run goes on, or the first failure of a part.
                 */
                [[nodiscard]] Result<bool> after_epoch(const UpdateAt& at, std::size_t step_runs);

            private:
                RunLifecycle();

                /** @brief Opens the file of each sink entry and adds its sink to the monitor. */
                [[nodiscard]] Status open_sinks(
                    const Config::TrainSpec& spec,
                    SushiRuntime::span<const std::string_view> metric_names);

                /// @brief The mean of the steps of the epoch that is running.
                Train::MetricMean mean_;

                /// @brief What calls a loss a spike; nothing without "spike_guard".
                std::optional<Train::SpikeGuard> guard_;

                /// @brief The files the sinks write, in the order of the file's entries.
                std::vector<std::unique_ptr<std::ofstream>> files_;

                /// @brief The sinks over the files, in the same order.
                std::vector<std::unique_ptr<Train::MetricSink>> sinks_;

                /// @brief What ends the run early; null without "early_stopping".
                std::unique_ptr<Train::EarlyStopping> stopping_;

                /// @brief What writes the files of the policy; null without "checkpoint_policy".
                std::unique_ptr<RunCheckpointStore> store_;

                /// @brief What decides the checkpoints; null without "checkpoint_policy".
                std::unique_ptr<Train::CheckpointPolicy> policy_;

                /// @brief What writes the records and feeds the two watchers.
                Train::RunMonitor monitor_;

                /// @brief The run the lifecycle serves; null before bind().
                const PreparedRun* run_ = nullptr;

                /// @brief The validation pass of the run; null for a file with none.
                ValidationPass* validation_ = nullptr;

                /// @brief The epochs this run has finished.
                std::int64_t epochs_finished_ = 0;
        };
    } // namespace Apps
} // namespace SushiAI
