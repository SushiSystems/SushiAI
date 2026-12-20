/**************************************************************************/
/* named_slots.hpp                                                        */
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
 * @file named_slots.hpp
 * @brief Declares the named parameter slots and the gradients the optimizer tests share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

namespace SushiAI
{
    /** @brief Holds what the tests of whole optimizers share. */
    namespace OptimTest
    {
        /**
         * @brief Returns a slot named @p name whose parameter holds ones and whose gradient
         *        holds zeros.
         * @param extents The extents of both tensors.
         */
        inline Optim::ParameterSlot make_named_slot(HostExecutionBackend& backend,
                                                    std::string name,
                                                    const std::vector<int64_t>& extents,
                                                    DType dtype = DType::Float32)
        {
            const SushiRuntime::span<const int64_t> shape(extents.data(), extents.size());
            Optim::ParameterSlot slot;
            slot.name = std::move(name);
            slot.parameter =
                SushiAI::Test::require_value(allocate_tensor(backend.engine(), shape, dtype));
            slot.gradient =
                SushiAI::Test::require_value(allocate_tensor(backend.engine(), shape, dtype));

            const std::size_t elements = static_cast<std::size_t>(slot.parameter.num_elements);
            SushiAI::Test::write_tensor(slot.parameter, std::vector<double>(elements, 1.0));
            SushiAI::Test::write_tensor(slot.gradient, std::vector<double>(elements, 0.0));

            return slot;
        }

        /**
         * @brief Returns the gradient of step @p step of a slot of @p elements elements.
         * @param salt Tells the slots of one model apart.
         * @return Multiples of 0.25 between -1.25 and 1.25, exact in float32.
         */
        inline std::vector<double> gradient_of(std::size_t elements, std::size_t step,
                                               std::size_t salt)
        {
            std::vector<double> values(elements, 0.0);

            for (std::size_t index = 0; index < elements; ++index)
            {
                const std::size_t cell = (index * 7 + step * 3 + salt * 5) % 11;
                values[index] = (static_cast<double>(cell) - 5.0) / 4.0;
            }

            return values;
        }
    } // namespace OptimTest
} // namespace SushiAI
