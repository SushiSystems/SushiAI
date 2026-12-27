/**************************************************************************/
/* agreement_mask.hpp                                                     */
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
 * @file agreement_mask.hpp
 * @brief Declares AgreementMask, which marks where a momentum agrees with its gradient.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md, section 5
 */

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Holds the least mean an agreement mask is divided by. */
        inline constexpr float K_AGREEMENT_FLOOR = 1e-3f;

        /** @brief Holds the tasks AgreementMask::record adds for one slot. */
        inline constexpr std::size_t K_AGREEMENT_TASKS = 3;

        /**
         * @struct AgreementOperands
         * @brief Names what the mask of one slot is taken over.
         */
        struct AgreementOperands
        {
            /** @brief The gradient of the slot, as the step wrote it. */
            SushiBLAS::Tensor* gradient = nullptr;

            /** @brief The momentum of the slot before this step's update. */
            SushiBLAS::Tensor* momentum = nullptr;

            /** @brief The scalars of the step, which the task reads when it runs. */
            const StepScalars* scalars = nullptr;

            /** @brief The slot of @ref scalars that holds beta, with 1 - beta behind it. */
            std::size_t beta = 0;

            /** @brief The slot of @ref scalars that holds 1 / the gradient loss scale. */
            std::size_t inverse_loss_scale = 0;

            /** @brief The step's one-element clip factor, or null. */
            const SushiBLAS::Tensor* clip = nullptr;
        };

        /**
         * @class AgreementMask
         * @brief Keeps one mask per slot: 1 / mean where momentum and gradient agree, else 0.
         */
        class AgreementMask final
        {
            public:
                /**
                 * @brief Allocates a mask the shape of each parameter and its one-element mean.
                 * @return The masks, or the failure of an allocation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<AgreementMask>> make(
                    SushiBLAS::Engine& engine,
                    const std::vector<ParameterSlot>& parameters) noexcept;

                /**
                 * @brief Records the tasks that fill the mask of slot @p index.
                 * @param operands Every pointer but the clip is set.
                 * @return The mask, which the tasks recorded behind this call may read.
                 * @pre index is below slot_count(); a larger index stops the process.
                 */
                SushiBLAS::Tensor& record(SushiBLAS::TaskRecorder& recorder, std::size_t index,
                                          const AgreementOperands& operands);

                /** @brief Returns the number of slots a mask is kept for. */
                [[nodiscard]] std::size_t slot_count() const noexcept { return entries_.size(); }

            private:
                /** @brief Holds the mask of one slot and the mean it is divided by. */
                struct Entry
                {
                    SushiBLAS::Tensor mask; /**< @brief Holds one value per element. */
                    SushiBLAS::Tensor mean; /**< @brief Holds the share of agreeing elements. */
                };

                /** @brief Takes ownership of tensors that make() has already allocated. */
                explicit AgreementMask(std::vector<Entry> entries) noexcept;

                /** @brief The entries, in slot order. */
                std::vector<Entry> entries_;
        };
    } // namespace Optim
} // namespace SushiAI
