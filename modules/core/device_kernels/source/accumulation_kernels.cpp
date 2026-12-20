/**************************************************************************/
/* accumulation_kernels.cpp                                               */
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
 * @file accumulation_kernels.cpp
 * @brief Implements the launcher that releases the mean of a sum of replays.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/optim_kernels.hpp>

#include <array>
#include <type_traits>
#include <SushiBLAS/elementwise/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        void record_release_mean(SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& value,
                                 SushiBLAS::Tensor& sum, const float* reciprocal,
                                 const char* task_name, SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 2> operands{&value, &sum};

            SushiBLAS::Dispatch::execute_zip_inplace(recorder, operands, task_name, op_id,
                                                     [reciprocal](auto& element, auto& total)
            {
                using T = std::decay_t<decltype(element)>;

                element = total * static_cast<T>(*reciprocal);
                total = static_cast<T>(0);
            });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
