/**************************************************************************/
/* sgd.hpp                                                                */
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
 * @file sgd.hpp
 * @brief Declares the stochastic gradient descent optimizer with momentum.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names an SGD in a training file and in the run state of a checkpoint. */
        inline constexpr std::string_view K_SGD_TYPE = "sgd";

        /**
         * @struct SGDOptions
         * @brief SGD's hyperparameters, with PyTorch's defaults where they have one.
         */
        struct SGDOptions
        {
            /** @brief Step size. */
            double learning_rate = 1e-2;

            /** @brief Momentum coefficient; 0 disables the buffer entirely. */
            double momentum = 0.0;

            /** @brief Damping applied to the gradient from step 2 onward. */
            double dampening = 0.0;

            /** @brief Coupled L2 penalty, added to the gradient. */
            double weight_decay = 0.0;

            /** @brief Decays every slot, also one whose ParameterSlot::decays is false. */
            bool decay_all = false;

            /** @brief Use Nesterov's look-ahead; requires momentum > 0 and dampening == 0. */
            bool nesterov = false;

            /**
             * @brief One fused kernel per parameter, or the separate ops.
             *
             * FUSED is the default and the shipping path; SEPARATE exists to be
             * compared against. See optimizer.hpp.
             */
            UpdateKernel kernel = UpdateKernel::Fused;
        };

        /**
         * @brief Lists the names of the state tensors an SGD over @p parameter_names keeps.
         * @param parameter_names The names of the slots, in slot order.
         * @param options The options the SGD is made with.
         * @return One momentum buffer name per slot, or none when the momentum is 0.
         */
        [[nodiscard]] std::vector<std::string> sgd_state_names(
            const std::vector<std::string>& parameter_names, const SGDOptions& options);

        /**
         * @class SGD
         * @brief The update rule above, applied to a fixed parameter set.
         */
        class SGD final : public Optimizer
        {
            public:
                /**
                 * @brief Validates the slots, the options and the groups and allocates the state.
                 * @param groups The groups the slots name by group_id; empty is one group that
                 *               changes nothing.
                 * @return The optimizer, or the first failure of validation or allocation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<SGD>> make(
                    ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                    SGDOptions options = {}, std::vector<ParameterGroup> groups = {}) noexcept;

                /** @brief True when the update is fused, and therefore replayable. */
                bool is_replay_invariant() const noexcept override
                {
                    return options_.kernel == UpdateKernel::Fused;
                }

                /** @brief Returns whether a momentum buffer exists to ramp. */
                [[nodiscard]] bool takes_momentum_warmup() const noexcept override
                {
                    return has_momentum_;
                }

                /** @brief Returns @ref K_SGD_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_SGD_TYPE;
                }

                /** @brief The hyperparameters in force. */
                const SGDOptions& options() const noexcept { return options_; }

                /** @brief Mutable access, for a learning-rate schedule. */
                SGDOptions& options() noexcept { return options_; }

                /** @brief Returns the step size the next update applies. */
                [[nodiscard]] double learning_rate() const noexcept override
                {
                    return options_.learning_rate;
                }

            protected:
                /** @brief Stores @p rate as the step size of the options. */
                void store_learning_rate(double rate) noexcept override
                {
                    options_.learning_rate = rate;
                }

                /** @brief Appends "<parameter>.momentum" per slot; nothing without momentum. */
                void append_state_tensors(std::vector<StateTensor>& tensors) override;

                /**
                 * @brief Records the update for every parameter onto @p recorder.
                 * @param recorder The recorder the update tasks are added to.
                 * @return One task for several parameters when fused, four or five each when not.
                 */
                std::size_t record_update(SushiBLAS::TaskRecorder& recorder) override;

                /**
                 * @brief Recomputes this step's scalars into the device buffer.
                 * @pre options() asks for momentum or nesterov only if make() allocated the
                 *      momentum buffer; otherwise the process stops.
                 */
                void write_step_scalars() override;

            private:
                struct State
                {
                    /** @brief The momentum buffer b; absent when momentum is off. */
                    SushiBLAS::Tensor buffer;

                    /** @brief SEPARATE only: g_t, kept off the graph's own gradient buffer. */
                    SushiBLAS::Tensor staged;
                };

                /**
                 * @brief Takes ownership of state that make() has already allocated.
                 * @pre validate_slots(parameters) has returned success.
                 */
                SGD(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                    std::vector<ParameterGroup> groups, SGDOptions options,
                    std::vector<State> state, StepScalars scalars, bool has_momentum) noexcept;

                /** @brief Records the fused kernels of every parameter; returns the task count. */
                std::size_t record_fused(SushiBLAS::TaskRecorder& recorder);

                /** @brief Records the separate ops of every parameter; returns the task count. */
                std::size_t record_separate(SushiBLAS::TaskRecorder& recorder);

                SGDOptions options_;
                std::vector<State> state_;
                StepScalars scalars_;

                /** @brief Whether a momentum buffer was allocated; fixed at construction. */
                bool has_momentum_ = false;
        };

        /**
         * @brief Builds an SGD optimizer from the keys of a configuration object.
         * @param backend Allocates its state buffers and runs its update; must outlive it.
         * @param attributes The optimizer's own keys; a key it does not know is refused.
         * @param context What to call this optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @return The optimizer, or the failure that refused its configuration.
         */
        [[nodiscard]] Result<std::unique_ptr<Optimizer>> make_sgd(
            ExecutionBackend& backend,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups = {}) noexcept;
    } // namespace Optim
} // namespace SushiAI
