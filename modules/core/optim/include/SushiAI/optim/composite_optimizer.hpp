/**************************************************************************/
/* composite_optimizer.hpp                                                */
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
 * @file composite_optimizer.hpp
 * @brief Declares CompositeOptimizer, one optimizer made of others that share its step.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/optimizer.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names a composite optimizer in a training file. */
        inline constexpr std::string_view K_COMPOSITE_TYPE = "composite";

        /** @brief Names the key of a composite that lists its parts. */
        inline constexpr std::string_view K_PARTS_KEY = "parts";

        /** @brief Names the key of a part that holds the section of its optimizer. */
        inline constexpr std::string_view K_PART_OPTIMIZER_KEY = "optimizer";

        /** @brief Holds the most characters the type name of a composite takes. */
        inline constexpr std::size_t K_COMPOSITE_NAME_LIMIT = 160;

        /**
         * @brief Builds the optimizer of one part from the type its section names.
         * @param attributes The part's own keys, its type left out.
         * @param context What to call the part's optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id.
         */
        using PartFactory = Result<std::unique_ptr<Optimizer>> (*)(
            ExecutionBackend& backend,
            std::string_view type,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups);

        class CompositeEvaluationWeights;

        /**
         * @class CompositeOptimizer
         * @brief Updates every slot through the one part that holds it, in one step.
         *
         * The parts share the step count, the loss scaler, the gradient transforms and the
         * clip of the composite. Its learning rate is the factor on each part's own rate.
         */
        class CompositeOptimizer final : public Optimizer
        {
            public:
                ~CompositeOptimizer() override;

                /**
                 * @brief Makes one optimizer of @p parts, which between them hold every slot.
                 * @param parameters Every slot, in the order of the model.
                 * @param parts The optimizers, in the order their updates are recorded.
                 * @return The optimizer, InvalidDescription for no part, a null part, a slot
                 *         that not exactly one part holds, a slot of a part that is not in
                 *         @p parameters, and what Optimizer::attach_part refuses.
                 */
                [[nodiscard]] static Result<std::unique_ptr<CompositeOptimizer>> make(
                    ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                    std::vector<std::unique_ptr<Optimizer>> parts,
                    std::vector<ParameterGroup> groups = {}) noexcept;

                /** @brief Returns whether the update of every part is replay invariant. */
                bool is_replay_invariant() const noexcept override;

                /** @brief Returns whether every part takes a momentum warmup. */
                [[nodiscard]] bool takes_momentum_warmup() const noexcept override;

                /**
                 * @brief Returns the name of this composition.
                 * @return "composite(", the type and slot count of each part while they fit
                 *         and "+N" for the N parts left, ")@" and sixteen hex digits that
                 *         change with the type and the slots of any part; at most
                 *         K_COMPOSITE_NAME_LIMIT characters.
                 */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return signature_;
                }

                /** @brief Returns the factor on the rate of every part; 1 until set. */
                [[nodiscard]] double learning_rate() const noexcept override { return factor_; }

                /** @brief Returns how many parts the composite holds. */
                [[nodiscard]] std::size_t part_count() const noexcept { return parts_.size(); }

                /**
                 * @brief Returns part @p index, in the order the updates are recorded.
                 * @pre @p index is below part_count(); a larger index stops the process.
                 */
                [[nodiscard]] const Optimizer& part(std::size_t index) const noexcept;

                /** @brief Returns the evaluation weights of the parts that keep their own. */
                [[nodiscard]] EvaluationWeights* evaluation_weights() noexcept override;

            protected:
                /** @brief Sets every part to its own rate times @p rate. */
                void store_learning_rate(double rate) noexcept override;

                /** @brief Appends the state tensors of every part, in part order. */
                void append_state_tensors(std::vector<StateTensor>& tensors) override;

                /** @brief Appends the host scalars of every part, each behind "part<i>.". */
                void append_state_scalars(std::vector<StateScalar>& scalars) const override;

                /** @brief Gives each part the scalars behind its prefix, with the prefix off. */
                void restore_state_scalars(
                    SushiRuntime::span<const StateScalar> scalars) noexcept override;

                /** @brief Lets every part take up what it prepared for the applied step. */
                void commit_step() noexcept override;

                /**
                 * @brief Records the update of every part onto @p recorder, in part order.
                 * @return The sum of the tasks the parts recorded.
                 */
                std::size_t record_update(SushiBLAS::TaskRecorder& recorder) override;

                /** @brief Writes this step's scalars of every part. */
                void write_step_scalars() override;

            private:
                /**
                 * @brief Takes the parts make() has checked.
                 * @param base_rates The rate each part was made with, in part order.
                 * @pre validate_slots(parameters) has returned success.
                 */
                CompositeOptimizer(ExecutionBackend& backend,
                                   std::vector<ParameterSlot> parameters,
                                   std::vector<ParameterGroup> groups,
                                   std::vector<std::unique_ptr<Optimizer>> parts,
                                   std::vector<double> base_rates,
                                   std::string signature) noexcept;

                /** @brief Attaches every part to this optimizer; the failure of one stops. */
                [[nodiscard]] Status attach_parts() noexcept;

                /** @brief The parts, in the order their updates are recorded. */
                std::vector<std::unique_ptr<Optimizer>> parts_;

                /** @brief The rate each part was made with, in part order. */
                std::vector<double> base_rates_;

                /** @brief The evaluation weights of the parts, or null when no part has any. */
                std::unique_ptr<CompositeEvaluationWeights> evaluation_;

                /** @brief What type_name() returns. */
                std::string signature_;

                /** @brief The factor on the rate of every part. */
                double factor_ = 1.0;
        };

        /**
         * @brief Builds a composite optimizer from the keys of a configuration object.
         * @param attributes Its own keys: the parts, each a slot rule and an optimizer section.
         * @param context What to call this optimizer in a diagnostic.
         * @param groups The groups the slots name by group_id; empty is one that changes nothing.
         * @param make_part Builds the optimizer of each part.
         * @return The optimizer, or the failure that refused its configuration.
         */
        [[nodiscard]] Result<std::unique_ptr<Optimizer>> make_composite(
            ExecutionBackend& backend,
            std::vector<ParameterSlot> parameters,
            const Config::Value& attributes,
            std::string_view context,
            std::vector<ParameterGroup> groups,
            PartFactory make_part) noexcept;
    } // namespace Optim
} // namespace SushiAI
