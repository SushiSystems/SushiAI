/**************************************************************************/
/* gradient_transform_chain.hpp                                           */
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
 * @file gradient_transform_chain.hpp
 * @brief Declares GradientTransformChain, the transforms of a step in the order they apply.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md, section 5
 */

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <SushiBLAS/engine/task_recorder.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/gradient_transform.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @class GradientTransformChain
         * @brief Applies its transforms to the gradients one after another.
         */
        class GradientTransformChain final
        {
            public:
                /**
                 * @brief Appends @p transform behind the transforms already held.
                 * @return Success, InvalidDescription for a null transform, or OutOfMemory.
                 */
                [[nodiscard]] Status add(std::unique_ptr<GradientTransform> transform) noexcept;

                /**
                 * @brief Records every transform, in the order they were added.
                 * @return The number of tasks recorded, or the first transform's failure.
                 */
                [[nodiscard]] Result<std::size_t> record(
                    SushiBLAS::TaskRecorder& recorder) noexcept;

                /** @brief Hands @p inverse_loss_scale to every transform before a replay. */
                void before_replay(float inverse_loss_scale) noexcept;

                /** @brief Returns the number of transforms held. */
                [[nodiscard]] std::size_t size() const noexcept { return transforms_.size(); }

                /**
                 * @brief Returns the transform at @p index, in the order of application.
                 * @pre index is below size(); a larger index stops the process.
                 */
                [[nodiscard]] const GradientTransform& at(std::size_t index) const noexcept;

            private:
                /** @brief The transforms, in the order they apply. */
                std::vector<std::unique_ptr<GradientTransform>> transforms_;
        };
    } // namespace Optim
} // namespace SushiAI
