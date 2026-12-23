/**************************************************************************/
/* run_preparation.hpp                                                    */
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
 * @file run_preparation.hpp
 * @brief Declares the build `sushiai train` runs before a run starts, and what owns it.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "run_preparation.hpp".
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/loss_scaler.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/rate_schedule.hpp>
#include <SushiAI/optim/sharpness_perturbation.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/train/freeze_rules.hpp>
#include "registries.hpp"
#include "teacher_build.hpp"
#include "training_run.hpp"
#include "training_setup.hpp"

namespace SushiAI
{
    namespace Optim
    {
        class WeightEMA;
    } // namespace Optim

    namespace Apps
    {
        class RunLifecycle;
        class ValidationPass;

        /**
         * @class RunBuild
         * @brief Owns everything `sushiai train` builds before a run starts and the PreparedRun
         *        over it.
         */
        class RunBuild final
        {
            public:
                /**
                 * @brief Rebuilds the step when @p epoch thaws parameters, carrying its state.
                 * @param step_runs The run count the training step goes on from.
                 * @pre No trainer of prepared() lives and the engine holds no recorded task.
                 */
                [[nodiscard]] Status thaw(std::int64_t epoch, std::size_t step_runs);

                RunBuild(const RunBuild&) = delete;
                RunBuild& operator=(const RunBuild&) = delete;
                RunBuild(RunBuild&&) = delete;
                RunBuild& operator=(RunBuild&&) = delete;
                ~RunBuild();

                /** @brief Returns the run input over the members of this build. */
                [[nodiscard]] PreparedRun& prepared() noexcept;

                /** @brief Returns the data, the model, the objective, the graph and the state. */
                [[nodiscard]] TrainingSetup& setup() noexcept;

                /** @brief Returns the optimizer over the parameters of the setup. */
                [[nodiscard]] Optim::Optimizer& optimizer() noexcept;

                /** @brief Returns the rate schedule of the file; null when it states none. */
                [[nodiscard]] const Optim::RateSchedule* schedule() const noexcept;

                /**
                 * @brief Returns what puts the averaged weights of the run into the state of the
                 *        setup, those of "ema" or of a schedule-free optimizer; else null.
                 */
                [[nodiscard]] Optim::EvaluationWeights* averaged_weights() noexcept;

                /** @brief Returns the rules of the file's "freeze" block, in its order. */
                [[nodiscard]] SushiRuntime::span<const Train::FreezeRule> freeze_rules()
                    const noexcept;

                /** @brief Returns the header's text for the weight average; "none" without one. */
                [[nodiscard]] const std::string& average_description() const noexcept;

            private:
                friend Result<std::unique_ptr<RunBuild>> prepare_run(
                    const Registries& registries, std::string_view origin,
                    const Config::TrainSpec& spec, const Config::ModelSpec& model_spec,
                    ExecutionBackend& backend, SetupScope scope);

                RunBuild();

                /** @brief Builds setup, optimizer, average and lifecycle under @p epoch's rules. */
                [[nodiscard]] Status build_step(std::int64_t epoch);

                /** @brief Builds the optimizer and its loss scaler over the grouped slots. */
                [[nodiscard]] Status build_optimizer(std::int64_t epoch);

                /** @brief Builds the weight average and makes it the first keeper. */
                [[nodiscard]] Status build_average();

                /** @brief Binds an averaged teacher to the average, when the run has one. */
                [[nodiscard]] Status bind_teacher();

                /** @brief Makes the lifecycle once and lists its keepers beside the average. */
                [[nodiscard]] Status build_lifecycle();

                /** @brief Builds prepared_ at @p start, then the validation the run states. */
                [[nodiscard]] Status build_run(const IO::RunProgress& start);

                /** @brief Lists the optimizer and then every keeper of the run. */
                [[nodiscard]] Result<std::vector<Optim::RunStateKeeper*>> carried_keepers() const;

                /** @brief What prepare_run() was given; each outlives the build. */
                const Registries* registries_ = nullptr;
                const Config::TrainSpec* spec_ = nullptr;
                const Config::ModelSpec* model_spec_ = nullptr;
                ExecutionBackend* backend_ = nullptr;
                SetupScope scope_ = SetupScope::Step;

                /// @brief The seed of the run and the rules of its "freeze" block.
                std::uint64_t seed_ = 0;
                std::vector<Train::FreezeRule> rules_;
                /** @brief The SAM the "sam" key states, unset without it. */
                std::optional<Optim::SharpnessOptions> sharpness_;

                /// @brief The epoch whose rules the built step holds.
                std::int64_t built_epoch_ = 0;

                /// @brief The data, the model, the objective, the graph, the state and the pool.
                std::unique_ptr<TrainingSetup> setup_;

                /// @brief The rate schedule of the file; null when it states none.
                std::unique_ptr<Optim::RateSchedule> schedule_;

                /// @brief The loss scaler the optimizer screens with; null scales no loss.
                std::unique_ptr<Optim::LossScaler> scaler_;

                /// @brief The optimizer over the parameters of the setup.
                std::unique_ptr<Optim::Optimizer> optimizer_;
                /// @brief The weight average of the file; null when it states none.
                std::unique_ptr<Optim::WeightEMA> average_;

                /// @brief The step of an averaged teacher; null without one.
                std::unique_ptr<StudentTeacher> student_teacher_;

                /// @brief What the run does behind a step and an epoch; null for a file with none.
                std::unique_ptr<RunLifecycle> lifecycle_;

                /// @brief The evaluation of the file's "validation"; null when it states none.
                std::unique_ptr<ValidationPass> validation_;
                /// @brief What a checkpoint of the run holds beside the optimizer's state.
                std::vector<Optim::RunStateKeeper*> keepers_;
                /// @brief The header's text for the weight average.
                std::string average_description_ = "none";

                /// @brief The run input over the members above.
                std::optional<PreparedRun> prepared_;
        };

        /**
         * @brief Builds what a training file describes, from the setup to the lifecycle,
         *        starts the state as the file says, and builds the PreparedRun.
         * @param spec Outlives the build.
         * @param backend Outlives the build; its engine allocates the tensors.
         * @param scope What the pool of the setup holds memory for.
         * @return The build, or the first failure of a read, a build, a weight load or a bind.
         */
        [[nodiscard]] Result<std::unique_ptr<RunBuild>> prepare_run(
            const Registries& registries, std::string_view origin, const Config::TrainSpec& spec,
            const Config::ModelSpec& model_spec, ExecutionBackend& backend, SetupScope scope);
    } // namespace Apps
} // namespace SushiAI
