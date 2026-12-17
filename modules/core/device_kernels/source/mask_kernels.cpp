/**************************************************************************/
/* mask_kernels.cpp                                                       */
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
 * @file mask_kernels.cpp
 * @brief Implements the causal-mask SYCL broadcast launcher for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <array>
#include <SushiBLAS/broadcast/dispatch.hpp>
#include <SushiBLAS/functor_map/scalar_binding.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        void record_causal_mask(SushiBLAS::TaskRecorder& recorder,
                                const SushiBLAS::Tensor& scores,
                                const SushiBLAS::Tensor& keep,
                                SushiBLAS::Tensor& masked,
                                double fill,
                                const char* task_name,
                                SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::BroadcastOperand, 1> vectors{
                {{&keep, SushiBLAS::BroadcastAxis::Trailing}}};
            SushiBLAS::Dispatch::execute_broadcast(
                recorder, scores, vectors, masked, task_name, op_id,
                SushiBLAS::Dispatch::bind_scalars(
                    [](auto x, auto keep_factor, auto replacement)
                    {
                        return keep_factor != decltype(keep_factor)(0) ? x : replacement;
                    },
                    SushiBLAS::Dispatch::ElementScalar(fill)),
                {fill});
        }
    } // namespace DeviceKernels
} // namespace SushiAI
