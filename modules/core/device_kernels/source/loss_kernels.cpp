/**************************************************************************/
/* loss_kernels.cpp                                                       */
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
 * @file loss_kernels.cpp
 * @brief Implements the log-softmax backward SYCL broadcast launcher for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <array>
#include <SushiBLAS/broadcast/broadcast.hpp>
#include <SushiBLAS/broadcast/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        void record_log_softmax_backward_scale(SushiBLAS::TaskRecorder& recorder,
                                               const SushiBLAS::Tensor& row_sums,
                                               SushiBLAS::Tensor& dx,
                                               const char* task_name,
                                               SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::BroadcastOperand, 1> row_sum_vector{
                {{&row_sums, SushiBLAS::BroadcastAxis::Leading}}};
            SushiBLAS::Dispatch::execute_broadcast(
                recorder, dx, row_sum_vector, dx, task_name, op_id,
                [](auto probability, auto row_sum)
                {
                    return -probability * row_sum;
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
