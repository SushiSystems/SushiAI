/**************************************************************************/
/* clip_by_global_norm.hpp                                                */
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
 * @file clip_by_global_norm.hpp
 * @brief Declares ClipByGlobalNorm, the transform that scales the update to a global norm.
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
#include <SushiAI/optim/gradient_clip.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names a ClipByGlobalNorm in a training file. */
        inline constexpr std::string_view K_CLIP_BY_GLOBAL_NORM_TYPE = "clip_by_global_norm";

        /**
         * @class ClipByGlobalNorm
         * @brief Folds the norms of the gradients into the factor the update kernel reads.
         */
        class ClipByGlobalNorm final : public GradientTransform
        {
            public:
                /**
                 * @brief Builds the clip over the gradients of @p slots.
                 * @return The transform; InvalidDescription for no slot, for gradients of more
                 *         than one element type and for what GradientClip::make() refuses; or
                 *         the failure of an allocation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<ClipByGlobalNorm>> make(
                    SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
                    double max_norm) noexcept;

                /** @brief Returns @ref K_CLIP_BY_GLOBAL_NORM_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_CLIP_BY_GLOBAL_NORM_TYPE;
                }

                /** @brief Records one norm per gradient and the task that folds them. */
                [[nodiscard]] Result<std::size_t> record(
                    SushiBLAS::TaskRecorder& recorder) noexcept override;

                /** @brief Writes the norm and @p inverse_loss_scale for the folding task. */
                void before_replay(float inverse_loss_scale) noexcept override;

                /** @brief Returns the factor of the clip; the gradients stay as they are. */
                [[nodiscard]] const SushiBLAS::Tensor* update_scale() const noexcept override
                {
                    return &clip_->scale();
                }

                /** @brief Returns the clip that holds the norm and the factor. */
                [[nodiscard]] GradientClip& clip() noexcept { return *clip_; }

            private:
                /** @brief Takes ownership of what make() allocated. */
                ClipByGlobalNorm(std::unique_ptr<GradientClip> clip,
                                 std::vector<SushiBLAS::Tensor> gradients) noexcept;

                /** @brief Holds the norms, the factor and the norm clipped to; never null. */
                std::unique_ptr<GradientClip> clip_;

                /** @brief Holds one gradient per slot, in slot order. */
                std::vector<SushiBLAS::Tensor> gradients_;
        };

        /**
         * @brief Builds a ClipByGlobalNorm from an entry of a 'gradient_transforms' list.
         * @param attributes The entry without its "type"; it states "max_norm".
         * @param context What to call the entry in a diagnostic.
         * @return The transform, or InvalidDescription for another key, for no "max_norm" and
         *         for what make() refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<GradientTransform>> make_clip_by_global_norm(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace Optim
} // namespace SushiAI
