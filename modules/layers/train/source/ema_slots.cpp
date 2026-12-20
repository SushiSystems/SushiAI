/**************************************************************************/
/* ema_slots.cpp                                                          */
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
 * @file ema_slots.cpp
 * @brief Implements the list of the tensors of a model that a weight average follows.
 * @author Mustafa Garip
 */

#include <SushiAI/train/ema_slots.hpp>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Returns whether a weight average follows tensors of @p dtype. */
            [[nodiscard]] bool is_averaged(DType dtype) noexcept
            {
                return is_real_float(dtype) && dtype != DType::Half;
            }

            /** @brief Lists the slots of @p state; an allocation throw escapes. */
            [[nodiscard]] Result<std::vector<Optim::EMASlot>> list_slots(NN::ModelState& state)
            {
                std::vector<Optim::EMASlot> slots;

                for (const NN::StateEntry& entry : state.entries())
                {
                    if (!is_averaged(entry.dtype))
                        continue;

                    SA_TRY_ASSIGN(SushiBLAS::Tensor* const tensor, state.tensor(entry.name));
                    slots.push_back(Optim::EMASlot{entry.name, *tensor});
                }

                SA_FAIL_IF(slots.empty(), StatusCode::InvalidDescription,
                           "The model state holds no float32 or float64 tensor for a weight "
                           "average to follow");
                return slots;
            }
        } // namespace

        Result<std::vector<Optim::EMASlot>> bind_ema_slots(NN::ModelState& state) noexcept
        {
            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                  [&state]() { return list_slots(state); });
        }
    } // namespace Train
} // namespace SushiAI
