/**************************************************************************/
/* transform_slots.hpp                                                    */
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
 * @file transform_slots.hpp
 * @brief Defines what every gradient transform does with the slots it is made over.
 * @author Mustafa Garip
 */

#pragma once

#include <string_view>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiLog/text/text_format.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @brief Checks the slots a gradient transform is made over.
         * @param type Names the transform in the refusal.
         * @return Success, InvalidDescription for no slot, or what validate_slots refuses.
         */
        [[nodiscard]] inline Status check_transform_slots(
            SushiRuntime::span<const ParameterSlot> slots, std::string_view type) noexcept
        {
            SA_FAIL_IF(slots.empty(), StatusCode::InvalidDescription,
                       "A '{}' gradient transform needs at least one parameter to work on", type);
            return validate_slots(slots);
        }

        /** @brief Returns the gradient of each slot, in slot order, or OutOfMemory. */
        [[nodiscard]] inline Result<std::vector<SushiBLAS::Tensor>> copy_gradients(
            SushiRuntime::span<const ParameterSlot> slots) noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<SushiBLAS::Tensor> gradients;
                gradients.reserve(slots.size());
                for (const ParameterSlot& slot : slots)
                    gradients.push_back(slot.gradient);
                return gradients;
            });
        }
    } // namespace Optim
} // namespace SushiAI
