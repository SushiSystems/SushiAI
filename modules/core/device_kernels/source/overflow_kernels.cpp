/**************************************************************************/
/* overflow_kernels.cpp                                                   */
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
 * @file overflow_kernels.cpp
 * @brief Defines the launcher of the task that totals a step's non-finite gradient counts.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/optim_kernels.hpp>

#include <cstddef>
#include <type_traits>
#include <SushiBLAS/elementwise/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        void record_global_overflow_reduce(SushiBLAS::TaskRecorder& recorder,
                                           SushiBLAS::Tensor& total,
                                           const SushiBLAS::Tensor& counts,
                                           const char* task_name,
                                           SushiRuntime::OperationID op_id)
        {
            const std::size_t count = static_cast<std::size_t>(counts.num_elements);

            SushiBLAS::Dispatch::execute_unary_inplace<SushiBLAS::Dispatch::Domain::Integral>(
                recorder, total, task_name, op_id,
                SushiBLAS::Dispatch::bind_reads(
                    [count](auto previous, auto slot_counts)
                    {
                        using T = std::decay_t<decltype(previous)>;

                        T sum = static_cast<T>(0);
                        for (std::size_t k = 0; k < count; ++k)
                            sum = sum + slot_counts[k];

                        return sum;
                    },
                    SushiBLAS::Dispatch::read_as_element(counts)));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
