/**************************************************************************/
/* musgd.hpp                                                              */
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
 * @file musgd.hpp
 * @brief Declares the optimizer that adds Muon's orthogonalised direction to SGD with momentum.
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
#include <SushiAI/optim/muon_direction.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names a MuSGD in a training file and in the run state of a checkpoint. */
        inline constexpr std::string_view K_MUSGD_TYPE = "musgd";

        /**
         * @struct MuSGDOptions
         * @brief MuSGD's hyperparameters.
         */
        struct MuSGDOptions
        {
            /** @brief Step size, before either weight. */
            double learning_rate = 1e-2;
            /** @brief Momentum coefficient of both halves. */
            double momentum = 0.9;
            /** @brief Coupled L2 penalty of the SGD half. */
            double weight_decay = 0.0;
            /** @brief Decays every slot, also one whose ParameterSlot::decays is false. */
            bool decay_all = false;
            /** @brief Use Nesterov's look-ahead in both halves; requires momentum > 0. */
            bool nesterov = true;
            /** @brief Weight of the orthogonalised direction on a matrix slot. */
            double muon_weight = 0.5;
            /** @brief Weight of the SGD update on a matrix slot; any other slot takes 1. */
            double sgd_weight = 0.5;
        };

        /**
         * @brief Checks the hyperparameters a MuSGD is made with.
         * @return Success, or InvalidDescription naming the option that is out of range.
         */
        [[nodiscard]] Status check_musgd_options(const MuSGDOptions& options) noexcept;

        /**
         * @class MuSGD
         * @brief SGD with momentum on every slot, plus Muon's direction on every matrix slot.
         *
         * A matrix slot is one muon_matrix_extents() gives extents for.
         */
        class MuSGD final : public Optimizer
        {
            public:
                /**
                 * @brief Validates the slots, the options and the groups and allocates the state.
                 * @param groups The groups the slots name by group_id; empty is one group that
                 *               changes nothing.
                 * @return The optimizer, or the first failure of validation or allocation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<MuSGD>> make(
                    ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                    MuSGDOptions options = {}, std::vector<ParameterGroup> groups = {}) noexcept;

                /** @brief Returns true: every scalar of the update is read at replay. */
                bool is_replay_invariant() const noexcept override { return true; }

                /** @brief Returns true: every slot keeps a momentum. */
                [[nodiscard]] bool takes_momentum_warmup() const noexcept override
                {
                    return true;
                }

                /** @brief Returns @ref K_MUSGD_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_MUSGD_TYPE;
                }

                /** @brief The hyperparameters in force. */
                const MuSGDOptions& options() const noexcept { return options_; }

                /** @brief Returns the step size the next update applies. */
                [[nodiscard]] double learning_rate() const noexcept override
                {
                    return options_.learning_rate;
                }

                /** @brief Returns how many slots take the orthogonalised direction. */
                [[nodiscard]] std::size_t matrix_count() const noexcept { return matrix_count_; }

            protected:
                /** @brief Stores @p rate as the step size of the options. */
                void store_learning_rate(double rate) noexcept override
                {
                    options_.learning_rate = rate;
                }

                /** @brief Appends "<parameter>.momentum", then ".muon_momentum" on a matrix. */
                void append_state_tensors(std::vector<StateTensor>& tensors) override;

                /**
                 * @brief Records the update of every parameter onto @p recorder.
                 * @return One task per slot, and for a matrix slot the tasks of its direction
                 *         and one that applies it.
                 */
                std::size_t record_update(SushiBLAS::TaskRecorder& recorder) override;

                /** @brief Recomputes this step's scalars into the device buffer. */
                void write_step_scalars() override;

            private:
                struct State
                {
                    /** @brief The momentum buffer of the SGD half. */
                    SushiBLAS::Tensor buffer;
                    /** @brief The direction of a matrix slot; absent on any other. */
                    std::optional<MuonDirection> direction;
                    /** @brief Where the Muon tuple of a matrix slot starts in the scalars. */
                    std::size_t muon_offset = 0;
                };

                /**
                 * @brief Takes ownership of state that make() has already allocated.
                 * @pre validate_slots(parameters) has returned success.
                 */
                MuSGD(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                      std::vector<ParameterGroup> groups, MuSGDOptions options,
                      std::vector<State> state, StepScalars scalars,
                      std::size_t matrix_count) noexcept;

                MuSGDOptions options_;
                std::vector<State> state_;
                StepScalars scalars_;
                /** @brief How many slots carry a direction; fixed at construction. */
                std::size_t matrix_count_ = 0;
        };

        /**
         * @brief Builds a MuSGD optimizer from the keys of a configuration object.
         * @param backend Allocates its state buffers and runs its update; must outlive it.
         * @param attributes The optimizer's own keys; a key it does not know is refused.
         * @param context What to call this optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @return The optimizer, or the failure that refused its configuration.
         */
        [[nodiscard]] Result<std::unique_ptr<Optimizer>> make_musgd(
            ExecutionBackend& backend,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups = {}) noexcept;
    } // namespace Optim
} // namespace SushiAI
