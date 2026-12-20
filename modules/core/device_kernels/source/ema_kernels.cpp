/**************************************************************************/
/* ema_kernels.cpp                                                        */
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
 * @file ema_kernels.cpp
 * @brief Implements the launcher that moves a running average towards its source.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/optim_kernels.hpp>

#include <array>
#include <type_traits>
#include "update_reads.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        void record_ema_slot(SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& shadow,
                             SushiBLAS::Tensor& source, const float* weight,
                             const SushiBLAS::Tensor* overflow, const char* task_name,
                             SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 2> operands{&shadow, &source};

            Detail::record_update(
                recorder, operands, nullptr, overflow, task_name, op_id,
                [weight](auto& average, auto& live, auto... reads)
                {
                    using T = std::decay_t<decltype(average)>;
                    const T share = static_cast<T>(*weight);

                    if (Detail::step_overflowed<T>(reads...) || share == static_cast<T>(0))
                        return;

                    // Each branch is exact at its end: a share of 1 writes the live value.
                    const T gap = live - average;
                    average = share < static_cast<T>(0.5)
                                  ? average + share * gap
                                  : live - gap * (static_cast<T>(1) - share);
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
