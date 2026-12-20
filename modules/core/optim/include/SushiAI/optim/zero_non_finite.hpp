/**************************************************************************/
/* zero_non_finite.hpp                                                    */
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
 * @file zero_non_finite.hpp
 * @brief Declares ZeroNonFinite, the transform that zeroes gradient elements that are not finite.
 * @author Mustafa Garip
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

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names a ZeroNonFinite in a training file. */
        inline constexpr std::string_view K_ZERO_NON_FINITE_TYPE = "zero_nans";

        /**
         * @class ZeroNonFinite
         * @brief Writes zero over every NaN and infinity of the gradients.
         */
        class ZeroNonFinite final : public GradientTransform
        {
            public:
                /**
                 * @brief Builds the transform over the gradients of @p slots.
                 * @return The transform, InvalidDescription for no slot or for slots that
                 *         validate_slots() refuses, or OutOfMemory.
                 */
                [[nodiscard]] static Result<std::unique_ptr<ZeroNonFinite>> make(
                    SushiRuntime::span<const ParameterSlot> slots) noexcept;

                /** @brief Returns @ref K_ZERO_NON_FINITE_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_ZERO_NON_FINITE_TYPE;
                }

                /** @brief Records one task per gradient and returns their number. */
                [[nodiscard]] Result<std::size_t> record(
                    SushiBLAS::TaskRecorder& recorder) noexcept override;

                /** @brief Writes nothing: the tasks read no scalar. */
                void before_replay(float inverse_loss_scale) noexcept override;

                /** @brief Returns null: the gradients themselves are rewritten. */
                [[nodiscard]] const SushiBLAS::Tensor* update_scale() const noexcept override
                {
                    return nullptr;
                }

            private:
                /** @brief Takes the gradients make() copied the handles of. */
                explicit ZeroNonFinite(std::vector<SushiBLAS::Tensor> gradients) noexcept;

                /** @brief Holds one gradient per slot, in slot order. */
                std::vector<SushiBLAS::Tensor> gradients_;
        };

        /**
         * @brief Builds a ZeroNonFinite from an entry of a 'gradient_transforms' list.
         * @param attributes The entry without its "type"; it takes no key.
         * @param context What to call the entry in a diagnostic.
         * @return The transform, or InvalidDescription for a key and for what make() refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<GradientTransform>> make_zero_non_finite(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace Optim
} // namespace SushiAI
