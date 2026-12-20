/**************************************************************************/
/* clip_by_value.hpp                                                      */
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
 * @file clip_by_value.hpp
 * @brief Declares ClipByValue, the transform that holds each gradient element inside a bound.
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
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names a ClipByValue in a training file. */
        inline constexpr std::string_view K_CLIP_BY_VALUE_TYPE = "clip_by_value";

        /**
         * @brief Checks a bound a gradient transform clips to.
         * @param what Names the bound in the refusal.
         * @return Success, or InvalidDescription for a bound that is not positive and finite.
         */
        [[nodiscard]] Status check_clip_bound(double bound, std::string_view what) noexcept;

        /**
         * @class ClipByValue
         * @brief Holds every element of the unscaled gradients inside [-limit, limit].
         */
        class ClipByValue final : public GradientTransform
        {
            public:
                /**
                 * @brief Builds the transform over the gradients of @p slots.
                 * @return The transform; InvalidDescription for no slot, for slots that
                 *         validate_slots() refuses and for a limit check_clip_bound refuses;
                 *         or the failure of an allocation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<ClipByValue>> make(
                    SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
                    double limit) noexcept;

                /** @brief Returns @ref K_CLIP_BY_VALUE_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_CLIP_BY_VALUE_TYPE;
                }

                /** @brief Records one task per gradient and returns their number. */
                [[nodiscard]] Result<std::size_t> record(
                    SushiBLAS::TaskRecorder& recorder) noexcept override;

                /** @brief Writes the limit in the scale the gradients hold. */
                void before_replay(float inverse_loss_scale) noexcept override;

                /** @brief Returns null: the gradients themselves are rewritten. */
                [[nodiscard]] const SushiBLAS::Tensor* update_scale() const noexcept override
                {
                    return nullptr;
                }

                /** @brief Returns the limit of an unscaled gradient element. */
                [[nodiscard]] double limit() const noexcept { return limit_; }

            private:
                /** @brief Takes ownership of what make() allocated. */
                ClipByValue(std::vector<SushiBLAS::Tensor> gradients, StepScalars scalars,
                            double limit) noexcept;

                /** @brief Holds one gradient per slot, in slot order. */
                std::vector<SushiBLAS::Tensor> gradients_;

                /** @brief Holds the limit times the loss scale. */
                StepScalars scalars_;

                /** @brief Holds the limit of an unscaled element. */
                double limit_;
        };

        /**
         * @brief Builds a ClipByValue from an entry of a 'gradient_transforms' list.
         * @param attributes The entry without its "type"; it states "limit".
         * @param context What to call the entry in a diagnostic.
         * @return The transform, or InvalidDescription for another key, for no "limit" and
         *         for what make() refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<GradientTransform>> make_clip_by_value(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace Optim
} // namespace SushiAI
