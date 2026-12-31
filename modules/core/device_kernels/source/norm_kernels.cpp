/**************************************************************************/
/* norm_kernels.cpp                                                       */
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
 * @file norm_kernels.cpp
 * @brief Implements the kernel launchers of layer normalisation for sushiai_device.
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
        void record_layer_norm_deviation(SushiBLAS::TaskRecorder& recorder,
                                         const SushiBLAS::Tensor& x,
                                         const SushiBLAS::Tensor& mean,
                                         SushiBLAS::Tensor& y,
                                         double epsilon,
                                         const char* task_name,
                                         SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::BroadcastOperand, 1> centre{
                {{&mean, SushiBLAS::BroadcastAxis::Leading}}};
            SushiBLAS::Dispatch::execute_broadcast(
                recorder, x, centre, y, task_name, op_id,
                SushiBLAS::Dispatch::bind_scalars(
                    [](auto value, auto centre_value, auto stabiliser)
                    {
                        const auto deviation = value - centre_value;
                        return deviation * deviation + stabiliser;
                    },
                    SushiBLAS::Dispatch::ElementScalar(epsilon)),
                {epsilon});
        }

        void record_layer_norm_apply(SushiBLAS::TaskRecorder& recorder,
                                     const SushiBLAS::Tensor& x,
                                     const SushiBLAS::Tensor& mean,
                                     const SushiBLAS::Tensor& inv_std,
                                     const SushiBLAS::Tensor& gamma,
                                     const SushiBLAS::Tensor& beta,
                                     SushiBLAS::Tensor& y,
                                     const char* task_name,
                                     SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::BroadcastOperand, 4> affine{
                {{&mean, SushiBLAS::BroadcastAxis::Leading},
                 {&inv_std, SushiBLAS::BroadcastAxis::Leading},
                 {&gamma, SushiBLAS::BroadcastAxis::Trailing},
                 {&beta, SushiBLAS::BroadcastAxis::Trailing}}};
            SushiBLAS::Dispatch::execute_broadcast(
                recorder, x, affine, y, task_name, op_id,
                [](auto value, auto centre_value, auto scale, auto gain, auto offset)
                {
                    return (value - centre_value) * scale * gain + offset;
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
