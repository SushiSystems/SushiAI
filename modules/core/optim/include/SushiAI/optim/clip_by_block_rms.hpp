/**************************************************************************/
/* clip_by_block_rms.hpp                                                  */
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
 * @file clip_by_block_rms.hpp
 * @brief Declares ClipByBlockRMS, the transform that bounds the root mean square of each gradient.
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
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names a ClipByBlockRMS in a training file. */
        inline constexpr std::string_view K_CLIP_BY_BLOCK_RMS_TYPE = "clip_by_block_rms";

        /**
         * @class ClipByBlockRMS
         * @brief Scales each gradient whose unscaled root mean square is over a threshold
         *        down to that threshold.
         */
        class ClipByBlockRMS final : public GradientTransform
        {
            public:
                /**
                 * @brief Builds the transform over the gradients of @p slots.
                 * @return The transform; InvalidDescription for no slot, for slots that
                 *         validate_slots() refuses and for a threshold check_clip_bound
                 *         refuses; or the failure of an allocation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<ClipByBlockRMS>> make(
                    SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
                    double threshold) noexcept;

                /** @brief Returns @ref K_CLIP_BY_BLOCK_RMS_TYPE. */
                [[nodiscard]] std::string_view type_name() const noexcept override
                {
                    return K_CLIP_BY_BLOCK_RMS_TYPE;
                }

                /** @brief Records a norm and a scaling per gradient and returns their number. */
                [[nodiscard]] Result<std::size_t> record(
                    SushiBLAS::TaskRecorder& recorder) noexcept override;

                /** @brief Writes the threshold and @p inverse_loss_scale for the tasks. */
                void before_replay(float inverse_loss_scale) noexcept override;

                /** @brief Returns null: the gradients themselves are rewritten. */
                [[nodiscard]] const SushiBLAS::Tensor* update_scale() const noexcept override
                {
                    return nullptr;
                }

                /** @brief Returns the root mean square a gradient is held to. */
                [[nodiscard]] double threshold() const noexcept { return threshold_; }

            private:
                /** @brief Takes ownership of what make() allocated. */
                ClipByBlockRMS(std::vector<SushiBLAS::Tensor> gradients,
                               SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena,
                               std::vector<SushiBLAS::Tensor> norms, StepScalars scalars,
                               double threshold) noexcept;

                /** @brief Holds one gradient per slot, in slot order. */
                std::vector<SushiBLAS::Tensor> gradients_;

                /** @brief Keeps the memory of the norms. */
                SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena_;

                /** @brief Holds the one-element Euclidean norm of each gradient. */
                std::vector<SushiBLAS::Tensor> norms_;

                /** @brief Holds the threshold and 1 / the loss scale. */
                StepScalars scalars_;

                /** @brief Holds the threshold of an unscaled gradient. */
                double threshold_;
        };

        /**
         * @brief Builds a ClipByBlockRMS from an entry of a 'gradient_transforms' list.
         * @param attributes The entry without its "type"; it states "threshold".
         * @param context What to call the entry in a diagnostic.
         * @return The transform, or InvalidDescription for another key, for no "threshold"
         *         and for what make() refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<GradientTransform>> make_clip_by_block_rms(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace Optim
} // namespace SushiAI
