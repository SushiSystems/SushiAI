/**************************************************************************/
/* lamb.hpp                                                               */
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
 * @file lamb.hpp
 * @brief Declares the LAMB optimizer, which scales each slot's Adam step by a trust ratio.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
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
        /** @brief Names a LAMB in a training file and in the run state of a checkpoint. */
        inline constexpr std::string_view K_LAMB_TYPE = "lamb";

        /**
         * @struct LambOptions
         * @brief LAMB's hyperparameters, with the defaults of its paper.
         */
        struct LambOptions
        {
            /** @brief Step size. */
            double learning_rate = 1e-3;
            /** @brief Weight of the first moment that is kept. */
            double beta1 = 0.9;
            /** @brief Weight of the second moment that is kept. */
            double beta2 = 0.999;
            /** @brief Added to the root of the second moment. */
            double eps = 1e-6;
            /** @brief Weight decay, part of the direction the trust ratio scales. */
            double weight_decay = 0.0;
            /** @brief The least weight norm the trust ratio is taken from. */
            double weight_norm_floor = 0.0;
            /** @brief The most weight norm the trust ratio is taken from; unset for no limit. */
            std::optional<double> weight_norm_ceiling;
            /** @brief Decays and scales every slot, also one whose ParameterSlot::decays is false. */
            bool decay_all = false;
        };

        /**
         * @brief Checks the hyperparameters a LAMB is made with.
         * @return Success, or InvalidDescription naming a coefficient outside its range.
         */
        [[nodiscard]] Status check_lamb_options(const LambOptions& options) noexcept;

        /**
         * @class Lamb
         * @brief Steps each slot along AdamW's direction, scaled to the norm of its weights.
         *
         * A slot that takes no weight decay keeps a trust ratio of 1.
         */
        class Lamb final : public Optimizer
        {
            public:
                /**
                 * @brief Validates the slots, the options and the groups and allocates the state.
                 * @param groups The groups the slots name by group_id; empty is one group that
                 *               changes nothing.
                 * @return The optimizer, or the first failure of validation or allocation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<Lamb>> make(
                    ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                    LambOptions options = {}, std::vector<ParameterGroup> groups = {}) noexcept;

                /** @brief Returns true: every scalar of the update is read at replay. */
                bool is_replay_invariant() const noexcept override { return true; }

                /** @brief Returns true: beta1 is the momentum a warmup ramps. */
                [[nodiscard]] bool takes_momentum_warmup() const noexcept override
                {
                    return true;
                }

                /** @brief Returns @ref K_LAMB_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_LAMB_TYPE;
                }

                /** @brief The hyperparameters in force. */
                const LambOptions& options() const noexcept { return options_; }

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

                /** @brief Appends both moments of each slot. */
                void append_state_tensors(std::vector<StateTensor>& tensors) override;

                /**
                 * @brief Records the update of every parameter onto @p recorder.
                 * @return The tasks recorded: two for a slot with no ratio, five for one with.
                 */
                std::size_t record_update(SushiBLAS::TaskRecorder& recorder) override;

                /** @brief Recomputes this step's scalars into the device buffer. */
                void write_step_scalars() override;

            private:
                /** @brief Holds the buffers of one slot; only the moments are run state. */
                struct State
                {
                    SushiBLAS::Tensor momentum;       /**< The first moment. */
                    SushiBLAS::Tensor velocity;       /**< The second moment. */
                    SushiBLAS::Tensor direction;      /**< This step's direction. */
                    SushiBLAS::Tensor parameter_norm; /**< One element. */
                    SushiBLAS::Tensor direction_norm; /**< One element. */
                    SushiBLAS::Tensor ratio;          /**< One element, the trust ratio. */
                };

                /**
                 * @brief Takes ownership of state that make() has already allocated.
                 * @pre validate_slots(parameters) has returned success.
                 */
                Lamb(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                     std::vector<ParameterGroup> groups, LambOptions options,
                     std::vector<State> state, StepScalars scalars) noexcept;

                LambOptions options_;
                /** @brief The buffers of each slot, in slot order. */
                std::vector<State> state_;
                StepScalars scalars_;
        };

        /**
         * @brief Builds a LAMB optimizer from the keys of a configuration object.
         * @param backend Allocates its state buffers and runs its update; must outlive it.
         * @param attributes The optimizer's own keys; a key it does not know is refused.
         * @param context What to call this optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @return The optimizer, or the failure that refused its configuration.
         */
        [[nodiscard]] Result<std::unique_ptr<Optimizer>> make_lamb(
            ExecutionBackend& backend,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups = {}) noexcept;
    } // namespace Optim
} // namespace SushiAI
