/**************************************************************************/
/* schedule_free_adamw.hpp                                                */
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
 * @file schedule_free_adamw.hpp
 * @brief Declares Schedule-Free AdamW, which averages its iterates instead of decaying the rate.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    namespace Optim
    {
        class ScheduleFreeAverage;

        /** @brief Names a ScheduleFreeAdamW in a training file and in the run state of a checkpoint. */
        inline constexpr std::string_view K_SCHEDULE_FREE_ADAMW_TYPE = "schedule_free_adamw";

        /**
         * @struct ScheduleFreeAdamWOptions
         * @brief The hyperparameters, with the defaults of the paper's implementation.
         */
        struct ScheduleFreeAdamWOptions
        {
            /** @brief Step size. */
            double learning_rate = 0.0025;
            /** @brief The momentum that mixes z and x into y, above 0 and below 1. */
            double beta1 = 0.9;
            /** @brief Weight of the second moment that is kept. */
            double beta2 = 0.999;
            /** @brief Added to the root of the second moment. */
            double eps = 1e-8;
            /** @brief Weight decay, taken at y. */
            double weight_decay = 0.0;
            /** @brief Decays every slot, also one whose ParameterSlot::decays is false. */
            bool decay_all = false;
        };

        /**
         * @brief Checks the hyperparameters a ScheduleFreeAdamW is made with.
         * @return Success, or InvalidDescription naming a coefficient outside its range.
         */
        [[nodiscard]] Status check_schedule_free_adamw_options(const ScheduleFreeAdamWOptions& options) noexcept;

        /**
         * @class ScheduleFreeAdamW
         * @brief Takes AdamW's preconditioned step on z and on y, and averages z into x.
         *
         * The trained weights are the iterate y; evaluation_weights() swaps the average x in.
         */
        class ScheduleFreeAdamW final : public Optimizer
        {
            public:
                /**
                 * @brief Validates the slots, the options and the groups and allocates the state.
                 * @param groups The groups the slots name by group_id; empty is one group that
                 *               changes nothing.
                 * @return The optimizer, or the first failure of validation or allocation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<ScheduleFreeAdamW>> make(
                    ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                    ScheduleFreeAdamWOptions options = {},
                    std::vector<ParameterGroup> groups = {}) noexcept;

                ~ScheduleFreeAdamW() override;

                /** @brief Returns true: every scalar of the update is read at replay. */
                bool is_replay_invariant() const noexcept override { return true; }

                /** @brief Returns @ref K_SCHEDULE_FREE_ADAMW_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_SCHEDULE_FREE_ADAMW_TYPE;
                }

                /** @brief The hyperparameters in force. */
                const ScheduleFreeAdamWOptions& options() const noexcept { return options_; }

                /** @brief Returns the step size the next update applies. */
                [[nodiscard]] double learning_rate() const noexcept override
                {
                    return options_.learning_rate;
                }

                /** @brief Returns the average x, which the model is evaluated with. */
                [[nodiscard]] EvaluationWeights* evaluation_weights() noexcept override;

            protected:
                /** @brief Stores @p rate as the step size of the options. */
                void store_learning_rate(double rate) noexcept override
                {
                    options_.learning_rate = rate;
                }

                /** @brief Appends the state tensors of each slot. */
                void append_state_tensors(std::vector<StateTensor>& tensors) override;

                /** @brief Appends the averaging weight's sum and largest rate. */
                void append_state_scalars(std::vector<StateScalar>& scalars) const override;

                /** @brief Restores what append_state_scalars() lists. */
                void restore_state_scalars(
                    SushiRuntime::span<const StateScalar> scalars) noexcept override;

                /** @brief Adds the applied step to the averaging weight. */
                void commit_step() noexcept override;

                /**
                 * @brief Records the update of every parameter onto @p recorder.
                 * @return One task per parameter.
                 */
                std::size_t record_update(SushiBLAS::TaskRecorder& recorder) override;

                /** @brief Recomputes this step's scalars into the device buffer. */
                void write_step_scalars() override;

            private:
                /**
                 * @brief Takes ownership of state that make() has already allocated.
                 * @pre validate_slots(parameters) has returned success.
                 */
                ScheduleFreeAdamW(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                       std::vector<ParameterGroup> groups, ScheduleFreeAdamWOptions options,
                       std::unique_ptr<ScheduleFreeAverage> average,
                       std::vector<SushiBLAS::Tensor> second_moments,
                       StepScalars scalars) noexcept;

                ScheduleFreeAdamWOptions options_;
                std::unique_ptr<ScheduleFreeAverage> average_;
                /** @brief The second moment of each slot, in slot order. */
                std::vector<SushiBLAS::Tensor> second_moments_;
                StepScalars scalars_;
        };

        /**
         * @brief Builds a Schedule-Free AdamW optimizer from the keys of a configuration object.
         * @param backend Allocates its state buffers and runs its update; must outlive it.
         * @param attributes The optimizer's own keys; a key it does not know is refused.
         * @param context What to call this optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @return The optimizer, or the failure that refused its configuration.
         */
        [[nodiscard]] Result<std::unique_ptr<Optimizer>> make_schedule_free_adamw(
            ExecutionBackend& backend,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups = {}) noexcept;
    } // namespace Optim
} // namespace SushiAI
