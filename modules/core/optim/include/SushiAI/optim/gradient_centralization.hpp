/**************************************************************************/
/* gradient_centralization.hpp                                            */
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
 * @file gradient_centralization.hpp
 * @brief Declares GradientCentralization, which takes the mean of each unit off its gradient.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md, section 5
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/unit_layout.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names a GradientCentralization in a training file. */
        inline constexpr std::string_view K_GRADIENT_CENTRALIZATION_TYPE = "centralize";

        /**
         * @class GradientCentralization
         * @brief Subtracts from each gradient element the mean over the fan of its unit.
         */
        class GradientCentralization final : public GradientTransform
        {
            public:
                /**
                 * @brief Builds the transform over the slots of @p slots that have a fan of
                 *        more than one element, and allocates one mean per unit of them.
                 * @return The transform; InvalidDescription for no slot and for slots that
                 *         validate_slots() or unit_layout_of() refuses; or an allocation's failure.
                 */
                [[nodiscard]] static Result<std::unique_ptr<GradientCentralization>> make(
                    SushiBLAS::Engine& engine,
                    SushiRuntime::span<const ParameterSlot> slots) noexcept;

                /** @brief Returns @ref K_GRADIENT_CENTRALIZATION_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_GRADIENT_CENTRALIZATION_TYPE;
                }

                /** @brief Records a mean and a subtraction per centred slot. */
                [[nodiscard]] Result<std::size_t> record(
                    SushiBLAS::TaskRecorder& recorder) noexcept override;

                /** @brief Writes nothing: the tasks read no scalar. */
                void before_replay(float inverse_loss_scale) noexcept override;

                /** @brief Returns null: the gradients themselves are rewritten. */
                [[nodiscard]] const SushiBLAS::Tensor* update_scale() const noexcept override
                {
                    return nullptr;
                }

                /** @brief Returns how many slots are centred. */
                [[nodiscard]] std::size_t centred_count() const noexcept
                {
                    return entries_.size();
                }

            private:
                /** @brief Holds one centred slot and the means of its units. */
                struct Entry
                {
                    SushiBLAS::Tensor gradient; /**< @brief The gradient it rewrites. */
                    SushiBLAS::Tensor means;    /**< @brief One mean per unit. */
                    UnitLayout layout;          /**< @brief The units of the slot. */
                };

                /** @brief Takes ownership of what make() allocated. */
                GradientCentralization(SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena,
                                       std::vector<Entry> entries) noexcept;

                /** @brief Keeps the memory of the means; null when no slot is centred. */
                SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena_;

                /** @brief Holds one entry per centred slot, in slot order. */
                std::vector<Entry> entries_;
        };

        /**
         * @brief Builds a GradientCentralization from an entry of a 'gradient_transforms' list.
         * @param attributes The entry without its "type"; it takes no key.
         * @param context What to call the entry in a diagnostic.
         * @return The transform, or InvalidDescription for a key and for what make() refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<GradientTransform>> make_gradient_centralization(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace Optim
} // namespace SushiAI
