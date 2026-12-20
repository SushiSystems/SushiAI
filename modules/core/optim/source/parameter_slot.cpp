/**************************************************************************/
/* parameter_slot.cpp                                                     */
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
 * @file parameter_slot.cpp
 * @brief Implements the check of a list of parameter slots.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/parameter_slot.hpp>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        Status validate_slots(SushiRuntime::span<const ParameterSlot> slots) noexcept
        {
            for (const ParameterSlot& slot : slots)
            {
                SA_FAIL_IF(slot.parameter.num_elements != slot.gradient.num_elements,
                           StatusCode::InvalidDescription,
                           "Parameter '{}' has {} elements but its gradient has {}",
                           slot.name, slot.parameter.num_elements, slot.gradient.num_elements);
                SA_FAIL_IF(slot.parameter.dtype != slot.gradient.dtype,
                           StatusCode::InvalidDescription,
                           "Parameter '{}' is {} but its gradient is {}",
                           slot.name, dtype_name(slot.parameter.dtype),
                           dtype_name(slot.gradient.dtype));
                SA_FAIL_IF(!is_real_float(slot.parameter.dtype), StatusCode::InvalidDescription,
                           "Parameter '{}' is {}; optimizers update real floating tensors only",
                           slot.name, dtype_name(slot.parameter.dtype));
                SA_FAIL_IF(slot.parameter.dtype == DType::Half, StatusCode::InvalidDescription,
                           "Parameter '{}' is half precision; SushiBLAS's RNG cannot initialise "
                           "half state and a half accumulator loses the small updates that make "
                           "momentum work. Keep parameters in float32.",
                           slot.name);
            }

            return Status();
        }
    } // namespace Optim
} // namespace SushiAI
