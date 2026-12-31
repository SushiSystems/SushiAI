/**************************************************************************/
/* compile_optim_kernels.cpp                                              */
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
 * @file compile_optim_kernels.cpp
 * @brief Checks at compile time that optim_kernels.hpp declares the optimizer launcher entry points on the host.
 * @author Mustafa Garip
 */

#include <type_traits>
#include <SushiAI/device_kernels/optim_kernels.hpp>

static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_adamw_fused_slot)>::value,
              "record_adamw_fused_slot must be declared as a host-callable function");
static_assert(
    std::is_function<decltype(SushiAI::DeviceKernels::record_adamw_cautious_slot)>::value,
    "record_adamw_cautious_slot must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_agreement_mask)>::value,
              "record_agreement_mask must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_agreement_scale)>::value,
              "record_agreement_scale must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_adopt_fused_slot)>::value,
              "record_adopt_fused_slot must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_gradient_clip_scale)>::value,
              "record_gradient_clip_scale must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_gradient_zero)>::value,
              "record_gradient_zero must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_gradient_clamp)>::value,
              "record_gradient_clamp must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_gradient_block_rms)>::value,
              "record_gradient_block_rms must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_unit_norms)>::value,
              "record_unit_norms must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_unit_means)>::value,
              "record_unit_means must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_unit_clip)>::value,
              "record_unit_clip must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_unit_centre)>::value,
              "record_unit_centre must be declared as a host-callable function");
static_assert(
    std::is_function<decltype(SushiAI::DeviceKernels::record_global_overflow_reduce)>::value,
    "record_global_overflow_reduce must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_sgd_fused_plain)>::value,
              "record_sgd_fused_plain must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_sgd_fused_momentum)>::value,
              "record_sgd_fused_momentum must be declared as a host-callable function");
