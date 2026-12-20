/**************************************************************************/
/* gradient_transform_chain.cpp                                           */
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
 * @file gradient_transform_chain.cpp
 * @brief Implements GradientTransformChain: the order of its transforms and their recording.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/gradient_transform_chain.hpp>

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Optim
    {
        Status GradientTransformChain::add(std::unique_ptr<GradientTransform> transform) noexcept
        {
            SA_FAIL_IF(transform == nullptr, StatusCode::InvalidDescription,
                       "A gradient transform chain holds no null transform");

            return Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                transforms_.push_back(std::move(transform));
                return Status();
            });
        }

        Result<std::size_t> GradientTransformChain::record(
            SushiBLAS::TaskRecorder& recorder) noexcept
        {
            std::size_t recorded = 0;
            for (const std::unique_ptr<GradientTransform>& transform : transforms_)
            {
                SA_TRY_ASSIGN(const std::size_t tasks, transform->record(recorder));
                recorded += tasks;
            }

            return recorded;
        }

        void GradientTransformChain::before_replay(float inverse_loss_scale) noexcept
        {
            for (const std::unique_ptr<GradientTransform>& transform : transforms_)
                transform->before_replay(inverse_loss_scale);
        }

        const GradientTransform& GradientTransformChain::at(std::size_t index) const noexcept
        {
            SA_FATAL_IF(index >= transforms_.size(),
                        "This chain holds {} gradient transforms; there is no transform {}",
                        transforms_.size(), index);

            return *transforms_[index];
        }
    } // namespace Optim
} // namespace SushiAI
