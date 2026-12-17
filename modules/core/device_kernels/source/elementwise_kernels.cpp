/**************************************************************************/
/* elementwise_kernels.cpp                                                */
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
 * @file elementwise_kernels.cpp
 * @brief Implements the dynamic-scale SYCL kernel launcher for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <SushiBLAS/elementwise/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        void record_dynamic_scale(SushiBLAS::TaskRecorder& recorder,
                                  SushiBLAS::Tensor& target,
                                  const SushiBLAS::Tensor& factor,
                                  const char* task_name,
                                  SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_unary_inplace(
                recorder, target, task_name, op_id,
                SushiBLAS::Dispatch::bind_reads(
                    [](auto v, auto f)
                    {
                        return v * f[0];
                    },
                    SushiBLAS::Dispatch::read_as_element(factor)));
        }
    } // namespace DeviceKernels
} // namespace SushiAI
