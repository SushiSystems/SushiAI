/**************************************************************************/
/* gradient_transform.hpp                                                 */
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
 * @file gradient_transform.hpp
 * @brief Declares GradientTransform, one rewrite of the gradients before an update reads them.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md, section 5
 */

#pragma once

#include <cstddef>
#include <string_view>

#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @class GradientTransform
         * @brief Changes the gradients of a step ahead of the update, by tasks that replay.
         */
        class GradientTransform
        {
            public:
                /** @brief Destroys the transform through the interface. */
                virtual ~GradientTransform() = default;

                /** @brief Returns the type a training file names the transform by. */
                [[nodiscard]] virtual std::string_view type_name() const noexcept = 0;

                /**
                 * @brief Records the tasks over the gradients the transform was made for.
                 * @return The number of tasks recorded, or the failure of the recording seam.
                 */
                [[nodiscard]] virtual Result<std::size_t> record(
                    SushiBLAS::TaskRecorder& recorder) noexcept = 0;

                /**
                 * @brief Writes the scalars the tasks read on the next replay.
                 * @param inverse_loss_scale 1 / the scale the gradients hold; 1 when unscaled.
                 */
                virtual void before_replay(float inverse_loss_scale) noexcept = 0;

                /**
                 * @brief Returns the one-element factor the update kernel multiplies each
                 *        gradient by, or null for a transform that rewrote the gradients itself.
                 */
                [[nodiscard]] virtual const SushiBLAS::Tensor* update_scale() const noexcept = 0;
        };
    } // namespace Optim
} // namespace SushiAI
