/**************************************************************************/
/* adaptive_gradient_clip.hpp                                             */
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
 * @file adaptive_gradient_clip.hpp
 * @brief Declares AdaptiveGradientClip, which bounds each unit's gradient by its weight's norm.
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
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/step_scalars.hpp>
#include <SushiAI/optim/unit_layout.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names an AdaptiveGradientClip in a training file. */
        inline constexpr std::string_view K_ADAPTIVE_GRADIENT_CLIP_TYPE = "adaptive_grad_clip";

        /**
         * @struct AdaptiveGradientClipOptions
         * @brief Holds the two numbers of an adaptive gradient clip.
         */
        struct AdaptiveGradientClipOptions
        {
            /** @brief The share of its weight's norm a unit's gradient norm may reach. */
            double clipping = 0.0;

            /** @brief The least norm a unit's weight counts as, so a zero weight can move. */
            double eps = 1e-3;
        };

        /**
         * @brief Checks the options of an adaptive gradient clip.
         * @return Success, or InvalidDescription for a number that is not positive and finite.
         */
        [[nodiscard]] Status check_adaptive_gradient_clip_options(
            const AdaptiveGradientClipOptions& options) noexcept;

        /**
         * @class AdaptiveGradientClip
         * @brief Scales each unit whose unscaled gradient norm is over clipping times the
         *        norm of its weight down to that bound.
         */
        class AdaptiveGradientClip final : public GradientTransform
        {
            public:
                /**
                 * @brief Builds the clip over @p slots and allocates two norms per unit.
                 * @return The transform; InvalidDescription for no slot, for slots that
                 *         validate_slots() or unit_layout_of() refuses and for options
                 *         check_adaptive_gradient_clip_options refuses; or an allocation's failure.
                 */
                [[nodiscard]] static Result<std::unique_ptr<AdaptiveGradientClip>> make(
                    SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
                    const AdaptiveGradientClipOptions& options) noexcept;

                /** @brief Returns @ref K_ADAPTIVE_GRADIENT_CLIP_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_ADAPTIVE_GRADIENT_CLIP_TYPE;
                }

                /** @brief Records two norms and a scaling per slot and returns their number. */
                [[nodiscard]] Result<std::size_t> record(
                    SushiBLAS::TaskRecorder& recorder) noexcept override;

                /** @brief Writes the options and @p inverse_loss_scale for the tasks. */
                void before_replay(float inverse_loss_scale) noexcept override;

                /** @brief Returns null: the gradients themselves are rewritten. */
                [[nodiscard]] const SushiBLAS::Tensor* update_scale() const noexcept override
                {
                    return nullptr;
                }

                /** @brief Returns the options the clip was made with. */
                [[nodiscard]] const AdaptiveGradientClipOptions& options() const noexcept
                {
                    return options_;
                }

            private:
                /** @brief Holds one slot and the norms of its units. */
                struct Entry
                {
                    SushiBLAS::Tensor parameter;       /**< @brief The weight of the slot. */
                    SushiBLAS::Tensor gradient;        /**< @brief The gradient it rewrites. */
                    SushiBLAS::Tensor gradient_norms;  /**< @brief One norm per unit. */
                    SushiBLAS::Tensor parameter_norms; /**< @brief One norm per unit. */
                    UnitLayout layout;                 /**< @brief The units of the slot. */
                };

                /** @brief Takes ownership of what make() allocated. */
                AdaptiveGradientClip(SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena,
                                     std::vector<Entry> entries, StepScalars scalars,
                                     const AdaptiveGradientClipOptions& options) noexcept;

                /** @brief Keeps the memory of the norms. */
                SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena_;

                /** @brief Holds one entry per slot, in slot order. */
                std::vector<Entry> entries_;

                /** @brief Holds the clipping, the floor and 1 / the loss scale. */
                StepScalars scalars_;

                /** @brief Holds the options of the clip. */
                AdaptiveGradientClipOptions options_;
        };

        /**
         * @brief Builds an AdaptiveGradientClip from an entry of a 'gradient_transforms' list.
         * @param attributes The entry without its "type"; it states "clipping" and may state "eps".
         * @param context What to call the entry in a diagnostic.
         * @return The transform, or InvalidDescription for another key, for no "clipping" and
         *         for what make() refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<GradientTransform>> make_adaptive_gradient_clip(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace Optim
} // namespace SushiAI
