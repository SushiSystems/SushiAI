/**************************************************************************/
/* adamw.hpp                                                              */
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
 * @file adamw.hpp
 * @brief Declares the AdamW optimizer with decoupled weight decay.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/agreement_mask.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names an AdamW in a training file and in the run state of a checkpoint. */
        inline constexpr std::string_view K_ADAMW_TYPE = "adamw";

        /**
         * @struct AdamWOptions
         * @brief AdamW's hyperparameters, with the reference defaults.
         */
        struct AdamWOptions
        {
            /** @brief Step size. */
            double learning_rate = 1e-3;

            /** @brief First-moment decay. */
            double beta1 = 0.9;

            /** @brief Second-moment decay. */
            double beta2 = 0.999;

            /** @brief Denominator floor, added after the bias correction. */
            double eps = 1e-8;

            /** @brief Decoupled weight decay, applied multiplicatively before the step. */
            double weight_decay = 0.01;

            /** @brief Decays every slot, also one whose ParameterSlot::decays is false. */
            bool decay_all = false;

            /** @brief Decays only an element whose sign agrees with its update's. */
            bool cautious_weight_decay = false;

            /** @brief Steps only an element whose first moment agrees with its gradient. */
            bool cautious = false;

            /**
             * @brief One fused kernel per parameter, or the twelve separate ops.
             *
             * FUSED is the default and the shipping path; SEPARATE exists to be
             * compared against. See optimizer.hpp.
             */
            UpdateKernel kernel = UpdateKernel::Fused;
        };

        /**
         * @brief Checks that @p options can be applied.
         * @return Success, or InvalidDescription naming beta1 or beta2 outside [0, 1), an eps
         *         that is not positive, or a cautious option under the separate kernel;
         *         AdamW::make() runs it before it allocates anything.
         */
        [[nodiscard]] Status check_adamw_options(const AdamWOptions& options) noexcept;

        /**
         * @brief Checks that @p index names a parameter of an AdamW that updates @p parameters.
         * @return Success, or InvalidDescription naming both counts when @p index is not below
         *         @p parameters; first_moment() and second_moment() stop the process on it.
         */
        [[nodiscard]] Status check_moment_index(std::size_t index, std::size_t parameters) noexcept;

        /**
         * @class AdamW
         * @brief The update above, applied to a fixed parameter set.
         */
        class AdamW final : public Optimizer
        {
            public:
                /**
                 * @brief Validates the slots, the options and the groups, then allocates and
                 *        zeroes the state.
                 * @param groups The groups the slots name by group_id; empty is one group that
                 *               changes nothing.
                 * @return The optimizer, or the first failure of validation, of allocation or of
                 *         the run that zeroes the state.
                 */
                [[nodiscard]] static Result<std::unique_ptr<AdamW>> make(
                    ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                    AdamWOptions options = {}, std::vector<ParameterGroup> groups = {}) noexcept;

                /** @brief True when the update is fused, and therefore replayable. */
                bool is_replay_invariant() const noexcept override
                {
                    return options_.kernel == UpdateKernel::Fused;
                }

                /** @brief Returns true: beta1 is the momentum a warmup ramps. */
                [[nodiscard]] bool takes_momentum_warmup() const noexcept override
                {
                    return true;
                }

                /** @brief Returns @ref K_ADAMW_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_ADAMW_TYPE;
                }

                /** @brief The hyperparameters in force. */
                const AdamWOptions& options() const noexcept { return options_; }

                /** @brief Mutable access, for a learning-rate schedule. */
                AdamWOptions& options() noexcept { return options_; }

                /** @brief Returns the step size the next update applies. */
                [[nodiscard]] double learning_rate() const noexcept override
                {
                    return options_.learning_rate;
                }

                /**
                 * @brief Returns parameter's first moment tensor for inspection.
                 * @param index Parameter slot index in registration order.
                 * @return First moment tensor reference.
                 * @pre index is less than parameter_count(); a larger index stops the process.
                 */
                const SushiBLAS::Tensor& first_moment(std::size_t index) const noexcept;

                /**
                 * @brief Parameter @p index's second moment, v.
                 * @param index Which parameter, in slot order.
                 * @return Its second moment.
                 * @pre index is less than parameter_count(); a larger index stops the process.
                 */
                const SushiBLAS::Tensor& second_moment(std::size_t index) const noexcept;

            protected:
                /** @brief Stores @p rate as the step size of the options. */
                void store_learning_rate(double rate) noexcept override
                {
                    options_.learning_rate = rate;
                }

                /** @brief Appends "<parameter>.first_moment" and ".second_moment" per slot. */
                void append_state_tensors(std::vector<StateTensor>& tensors) override;

                /**
                 * @brief Records the update for every parameter into @p recorder.
                 * @param recorder The recorder the tasks are added to; nothing is executed.
                 * @return One task per parameter when fused and four when cautious; twelve
                 *         with decay and eleven without, when not fused.
                 */
                std::size_t record_update(SushiBLAS::TaskRecorder& recorder) override;

                /**
                 * @brief Recomputes this step's scalars into the device buffer.
                 */
                void write_step_scalars() override;

            private:
                struct State
                {
                    SushiBLAS::Tensor first;    /**< m, the first moment. */
                    SushiBLAS::Tensor second;   /**< v, the second moment. */

                    // SEPARATE only: registers in the fused kernel.
                    SushiBLAS::Tensor denom;    /**< The denominator, and g^2 before it. */
                    SushiBLAS::Tensor update;   /**< m / denom. */
                    SushiBLAS::Tensor ones;     /**< All ones, so eps can be added elementwise. */
                };

                /**
                 * @brief Takes ownership of state that make() has already allocated.
                 * @pre validate_slots(parameters) has returned success.
                 */
                AdamW(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                      std::vector<ParameterGroup> groups, AdamWOptions options,
                      std::vector<State> state, StepScalars scalars,
                      std::unique_ptr<AgreementMask> agreement) noexcept;

                /** @brief Records one fused kernel per parameter; returns the task count. */
                std::size_t record_fused(SushiBLAS::TaskRecorder& recorder);

                /** @brief Records the twelve separate ops per parameter; returns the task count. */
                std::size_t record_separate(SushiBLAS::TaskRecorder& recorder);

                /** @brief Records the cautious update of every parameter; returns the tasks. */
                std::size_t record_cautious(SushiBLAS::TaskRecorder& recorder);

                AdamWOptions options_;
                std::vector<State> state_;
                StepScalars scalars_;

                /** @brief The masks of the cautious option; null without it. */
                std::unique_ptr<AgreementMask> agreement_;
        };

        /**
         * @brief Builds an AdamW optimizer from the keys of a configuration object.
         * @param backend Allocates its state buffers and runs its update; must outlive it.
         * @param attributes The optimizer's own keys; a key it does not know is refused.
         * @param context What to call this optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @return The optimizer, or the failure that refused its configuration.
         */
        [[nodiscard]] Result<std::unique_ptr<Optimizer>> make_adamw(
            ExecutionBackend& backend,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups = {}) noexcept;
    } // namespace Optim
} // namespace SushiAI
