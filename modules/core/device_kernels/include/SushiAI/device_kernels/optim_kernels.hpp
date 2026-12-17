/**************************************************************************/
/* optim_kernels.hpp                                                      */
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
 * @file optim_kernels.hpp
 * @brief Declares the SYCL optimizer kernel launchers exported by sushiai_device.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/device_kernels/export.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        /** @brief Records one fused AdamW update task for a single parameter slot. */
        SA_DEVICE_API void record_adamw_fused_slot(SushiBLAS::TaskRecorder& recorder,
                                                   SushiBLAS::Tensor& parameter,
                                                   SushiBLAS::Tensor& gradient,
                                                   SushiBLAS::Tensor& first_moment,
                                                   SushiBLAS::Tensor& second_moment,
                                                   const float* scalars,
                                                   const std::int64_t* gate,
                                                   std::size_t slot_index,
                                                   const SushiBLAS::Tensor* clip,
                                                   bool decays,
                                                   const char* task_name,
                                                   SushiRuntime::OperationID op_id);

        /** @brief Records the global-norm gradient clip scale reduction task. */
        SA_DEVICE_API void record_gradient_clip_scale(SushiBLAS::TaskRecorder& recorder,
                                                      SushiBLAS::Tensor& scale,
                                                      const SushiBLAS::Tensor& norms,
                                                      const float* scalars,
                                                      std::size_t gradient_count,
                                                      const char* task_name,
                                                      SushiRuntime::OperationID op_id);

        /** @brief Records one fused SGD update task for a parameter without momentum. */
        SA_DEVICE_API void record_sgd_fused_plain(SushiBLAS::TaskRecorder& recorder,
                                                  SushiBLAS::Tensor& parameter,
                                                  SushiBLAS::Tensor& gradient,
                                                  const float* scalars,
                                                  const std::int64_t* gate,
                                                  std::size_t slot_index,
                                                  const SushiBLAS::Tensor* clip,
                                                  bool decays,
                                                  const char* task_name,
                                                  SushiRuntime::OperationID op_id);

        /** @brief Records one fused SGD update task for a parameter with a momentum buffer. */
        SA_DEVICE_API void record_sgd_fused_momentum(SushiBLAS::TaskRecorder& recorder,
                                                     SushiBLAS::Tensor& parameter,
                                                     SushiBLAS::Tensor& gradient,
                                                     SushiBLAS::Tensor& buffer,
                                                     const float* scalars,
                                                     const std::int64_t* gate,
                                                     std::size_t slot_index,
                                                     const SushiBLAS::Tensor* clip,
                                                     bool decays,
                                                     const char* task_name,
                                                     SushiRuntime::OperationID op_id);
    } // namespace DeviceKernels
} // namespace SushiAI
