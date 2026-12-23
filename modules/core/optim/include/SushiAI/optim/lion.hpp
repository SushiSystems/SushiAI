/**************************************************************************/
/* lion.hpp                                                               */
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
 * @file lion.hpp
 * @brief Declares the Lion optimizer, which steps by the sign of an interpolated momentum.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names a Lion in a training file and in the run state of a checkpoint. */
        inline constexpr std::string_view K_LION_TYPE = "lion";

        /**
         * @struct LionOptions
         * @brief Lion's hyperparameters, with the defaults of its paper.
         */
        struct LionOptions
        {
            /** @brief Step size. */
            double learning_rate = 1e-4;
            /** @brief Weight of the momentum in the sign that is applied. */
            double beta1 = 0.9;
            /** @brief Weight of the momentum in the momentum that is kept. */
            double beta2 = 0.99;
            /** @brief Decoupled weight decay. */
            double weight_decay = 0.0;
            /** @brief Decays every slot, also one whose ParameterSlot::decays is false. */
            bool decay_all = false;
        };

        /**
         * @brief Checks the hyperparameters a Lion is made with.
         * @return Success, or InvalidDescription naming the coefficient outside [0, 1).
         */
        [[nodiscard]] Status check_lion_options(const LionOptions& options) noexcept;

        /**
         * @class Lion
         * @brief Steps every element by the sign of beta1 m + (1 - beta1) g, in one kernel.
         */
        class Lion final : public Optimizer
        {
            public:
                /**
                 * @brief Validates the slots, the options and the groups and allocates the state.
                 * @param groups The groups the slots name by group_id; empty is one group that
                 *               changes nothing.
                 * @return The optimizer, or the first failure of validation or allocation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<Lion>> make(
                    ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                    LionOptions options = {}, std::vector<ParameterGroup> groups = {}) noexcept;

                /** @brief Returns true: every scalar of the update is read at replay. */
                bool is_replay_invariant() const noexcept override { return true; }

                /** @brief Returns true: beta1 is the momentum a warmup ramps. */
                [[nodiscard]] bool takes_momentum_warmup() const noexcept override
                {
                    return true;
                }

                /** @brief Returns @ref K_LION_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_LION_TYPE;
                }

                /** @brief The hyperparameters in force. */
                const LionOptions& options() const noexcept { return options_; }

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

                /** @brief Appends "<parameter>.momentum" per slot. */
                void append_state_tensors(std::vector<StateTensor>& tensors) override;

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
                Lion(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                     std::vector<ParameterGroup> groups, LionOptions options,
                     std::vector<SushiBLAS::Tensor> momentum, StepScalars scalars) noexcept;

                LionOptions options_;
                /** @brief The momentum of each slot, in slot order. */
                std::vector<SushiBLAS::Tensor> momentum_;
                StepScalars scalars_;
        };

        /**
         * @brief Builds a Lion optimizer from the keys of a configuration object.
         * @param backend Allocates its state buffers and runs its update; must outlive it.
         * @param attributes The optimizer's own keys; a key it does not know is refused.
         * @param context What to call this optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @return The optimizer, or the failure that refused its configuration.
         */
        [[nodiscard]] Result<std::unique_ptr<Optimizer>> make_lion(
            ExecutionBackend& backend,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups = {}) noexcept;
    } // namespace Optim
} // namespace SushiAI
