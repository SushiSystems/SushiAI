/**************************************************************************/
/* muon.hpp                                                               */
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
 * @file muon.hpp
 * @brief Declares Muon, the optimizer that steps along the orthogonalised momentum of a matrix.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/muon_direction.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/orthogonalizer.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names a Muon in a training file and in the run state of a checkpoint. */
        inline constexpr std::string_view K_MUON_TYPE = "muon";

        /** @brief Holds the factor MuonScale::Rms puts on sqrt(max(rows, columns)). */
        inline constexpr double K_MUON_RMS_FACTOR = 0.2;

        /** @brief Names MuonScale::Aspect in a training file. */
        inline constexpr std::string_view K_MUON_ASPECT_SCALE = "aspect";

        /** @brief Names MuonScale::Rms in a training file. */
        inline constexpr std::string_view K_MUON_RMS_SCALE = "rms";

        /** @brief Names what scales the orthogonalised direction of a matrix. */
        enum class MuonScale : std::uint8_t
        {
            Aspect, /**< sqrt(max(1, rows / columns)). */
            Rms,    /**< K_MUON_RMS_FACTOR sqrt(max(rows, columns)). */
        };

        /**
         * @struct MuonScaleEntry
         * @brief One row of @ref K_MUON_SCALE_REGISTRY.
         */
        struct MuonScaleEntry
        {
            /** @brief The name a configuration file spells. */
            std::string_view type;

            /** @brief The rule the name stands for. */
            MuonScale scale;
        };

        /** @brief Every scale rule a configuration file may name. */
        inline constexpr std::array<MuonScaleEntry, 2> K_MUON_SCALE_REGISTRY = {
            MuonScaleEntry{K_MUON_ASPECT_SCALE, MuonScale::Aspect},
            MuonScaleEntry{K_MUON_RMS_SCALE, MuonScale::Rms},
        };

        /**
         * @struct MuonOptions
         * @brief Muon's hyperparameters.
         */
        struct MuonOptions
        {
            /** @brief Step size, before the scale of a slot. */
            double learning_rate = 0.02;

            /** @brief Momentum coefficient, in [0, 1). */
            double momentum = 0.95;

            /** @brief Orthogonalise Nesterov's look-ahead; requires momentum > 0. */
            bool nesterov = true;

            /** @brief Decoupled weight decay: the parameter shrinks by rate times this. */
            double weight_decay = 0.0;

            /** @brief Decays every slot, also one whose ParameterSlot::decays is false. */
            bool decay_all = false;

            /** @brief A key of K_ORTHOGONALIZER_REGISTRY, held in static storage. */
            std::string_view orthogonalizer = K_POLAR_EXPRESS_TYPE;

            /** @brief How many rounds the orthogonalizer runs; at least 1. */
            std::size_t rounds = 5;

            /** @brief What scales the direction of a slot. */
            MuonScale scale = MuonScale::Aspect;
        };

        /**
         * @brief Checks the hyperparameters a Muon is made with.
         * @return Success, or InvalidDescription naming the option that is out of range.
         */
        [[nodiscard]] Status check_muon_options(const MuonOptions& options) noexcept;

        /** @brief Returns the factor @p rule puts on the direction of a matrix of @p extents. */
        [[nodiscard]] double muon_update_scale(MuonScale rule,
                                               const MatrixExtents& extents) noexcept;

        /**
         * @class Muon
         * @brief Steps every slot along its orthogonalised momentum, with decoupled decay.
         *
         * Every slot is a matrix, one muon_matrix_extents() gives extents for.
         */
        class Muon final : public Optimizer
        {
            public:
                /**
                 * @brief Validates the slots, the options and the groups and allocates the state.
                 * @param groups The groups the slots name by group_id; empty is one group that
                 *               changes nothing.
                 * @return The optimizer, InvalidDescription naming a slot that is no matrix,
                 *         or the first other failure of validation or allocation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<Muon>> make(
                    ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                    MuonOptions options = {}, std::vector<ParameterGroup> groups = {}) noexcept;

                /** @brief Returns true: every scalar of the update is read at replay. */
                bool is_replay_invariant() const noexcept override { return true; }

                /** @brief Returns true: every direction keeps a momentum. */
                [[nodiscard]] bool takes_momentum_warmup() const noexcept override
                {
                    return true;
                }

                /** @brief Returns @ref K_MUON_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_MUON_TYPE;
                }

                /** @brief The hyperparameters in force. */
                const MuonOptions& options() const noexcept { return options_; }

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

                /** @brief Appends "<parameter>.momentum" for every slot. */
                void append_state_tensors(std::vector<StateTensor>& tensors) override;

                /**
                 * @brief Records the update of every parameter onto @p recorder.
                 * @return The tasks of each slot's direction and one that applies it.
                 */
                std::size_t record_update(SushiBLAS::TaskRecorder& recorder) override;

                /** @brief Recomputes this step's scalars into the device buffer. */
                void write_step_scalars() override;

            private:
                /**
                 * @brief Takes ownership of state that make() has already allocated.
                 * @pre validate_slots(parameters) has returned success.
                 */
                Muon(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                     std::vector<ParameterGroup> groups, MuonOptions options,
                     std::vector<MuonDirection> directions, StepScalars scalars) noexcept;

                MuonOptions options_;

                /** @brief The direction of every slot, in slot order. */
                std::vector<MuonDirection> directions_;

                StepScalars scalars_;
        };

        /**
         * @brief Builds a Muon optimizer from the keys of a configuration object.
         * @param backend Allocates its state buffers and runs its update; must outlive it.
         * @param attributes The optimizer's own keys; a key it does not know is refused.
         * @param context What to call this optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @return The optimizer, or the failure that refused its configuration.
         */
        [[nodiscard]] Result<std::unique_ptr<Optimizer>> make_muon(
            ExecutionBackend& backend,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups = {}) noexcept;
    } // namespace Optim
} // namespace SushiAI
