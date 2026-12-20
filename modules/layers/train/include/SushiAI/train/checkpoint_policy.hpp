/**************************************************************************/
/* checkpoint_policy.hpp                                                  */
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
 * @file checkpoint_policy.hpp
 * @brief Declares the policy that decides which checkpoints of a run are written and kept.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/train/metric_goal.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the training-file key that asks for a CheckpointPolicy. */
        inline constexpr std::string_view K_CHECKPOINT_POLICY_KEY = "checkpoint_policy";

        /** @brief Names the file a policy writes after every observation. */
        inline constexpr std::string_view K_LAST_CHECKPOINT_FILE = "last.sushi";

        /** @brief Names the file a policy writes at each best value. */
        inline constexpr std::string_view K_BEST_CHECKPOINT_FILE = "best.sushi";

        /**
         * @class CheckpointStore
         * @brief Writes the run as it stands to a file, and removes a file written earlier.
         */
        class CheckpointStore
        {
            public:
                virtual ~CheckpointStore() = default;

                /** @brief Writes the run as it stands to @p path, replacing what is there. */
                [[nodiscard]] virtual Status save(const std::filesystem::path& path) noexcept = 0;

                /** @brief Removes the file at @p path; a file that is absent is no failure. */
                [[nodiscard]] virtual Status remove(
                    const std::filesystem::path& path) noexcept = 0;
        };

        /** @brief States which checkpoints a CheckpointPolicy writes and keeps. */
        struct CheckpointPolicyOptions
        {
            std::filesystem::path directory;        /**< Where every file of the policy goes. */
            MetricGoal goal = MetricGoal::Minimise; /**< Which way the watched value gets better. */
            bool save_last = true;       /**< Whether last.sushi follows every observation. */
            bool save_best = true;       /**< Whether best.sushi follows each best value. */
            std::int64_t keep_top_k = 0; /**< How many epoch files are kept; 0 writes none. */
        };

        /** @brief Names one epoch file a policy keeps and the value it was written at. */
        struct KeptCheckpoint
        {
            std::int64_t epoch = 0; /**< The epoch of the training the file follows, from 1. */
            double value = 0.0;     /**< The watched value of that epoch. */
        };

        /**
         * @class CheckpointPolicy
         * @brief Writes last.sushi, best.sushi and the best keep_top_k epoch files of a run
         *        through a CheckpointStore; a run checkpoint keeps what it has decided.
         */
        class CheckpointPolicy final : public Optim::RunStateKeeper
        {
            public:
                /**
                 * @brief Builds the policy.
                 * @param store Outlives the policy.
                 * @return InvalidDescription for an empty directory, a negative keep_top_k
                 *         or options that write no file.
                 */
                [[nodiscard]] static Result<std::unique_ptr<CheckpointPolicy>> make(
                    const CheckpointPolicyOptions& options, CheckpointStore& store) noexcept;

                /**
                 * @brief Takes the watched value of @p epoch and writes what the options ask.
                 * @param epoch The epoch of the training, from 1, larger than every one given.
                 * @param value A value that is not finite is never a best and never kept.
                 * @return Success, or the first failure of the store.
                 */
                [[nodiscard]] Status observe(std::int64_t epoch, double value) noexcept;

                /** @brief Returns the best value seen, or nothing before the first finite one. */
                [[nodiscard]] std::optional<double> best() const noexcept;

                /** @brief Returns the epoch files kept, best first; an equal value by epoch. */
                [[nodiscard]] SushiRuntime::span<const KeptCheckpoint> kept() const noexcept;

                /** @brief Returns the path of the epoch file of @p epoch. */
                [[nodiscard]] std::filesystem::path epoch_path(std::int64_t epoch) const;

                /** @brief Appends the best value and each kept epoch with its value. */
                [[nodiscard]] Status append_run_state(Optim::RunState& state) noexcept override;

                /** @brief Takes the best value and the kept epochs back. */
                [[nodiscard]] Status restore_run_scalars(
                    SushiRuntime::span<const Optim::StateScalar> scalars) noexcept override;

            private:
                /** @brief Keeps the options make() checked and the store. */
                CheckpointPolicy(const CheckpointPolicyOptions& options,
                                 CheckpointStore& store) noexcept;

                /** @brief Writes the epoch file of @p epoch when @p value is among the best. */
                [[nodiscard]] Status keep_among_best(std::int64_t epoch, double value);

                /** @brief Holds which files are written. */
                CheckpointPolicyOptions options_;

                /** @brief Writes and removes the files; not owned. */
                CheckpointStore* store_;

                /** @brief Holds the best value; not finite before the first finite one. */
                double best_;

                /** @brief Holds the epoch files kept, best first. */
                std::vector<KeptCheckpoint> kept_;
        };
    } // namespace Train
} // namespace SushiAI
