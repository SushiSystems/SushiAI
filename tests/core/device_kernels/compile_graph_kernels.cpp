/**************************************************************************/
/* compile_graph_kernels.cpp                                              */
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
 * @file compile_graph_kernels.cpp
 * @brief Checks at compile time that graph_kernels.hpp declares the graph launcher entry points on the host.
 * @author Mustafa Garip
 */

#include <type_traits>
#include <SushiAI/device_kernels/graph_kernels.hpp>

static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_dynamic_scale)>::value,
              "record_dynamic_scale must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_gemm_bias)>::value,
              "record_gemm_bias must be declared as a host-callable function");
static_assert(
    std::is_function<decltype(SushiAI::DeviceKernels::record_batchnorm_statistics)>::value,
    "record_batchnorm_statistics must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_batchnorm_apply)>::value,
              "record_batchnorm_apply must be declared as a host-callable function");
static_assert(
    std::is_function<decltype(SushiAI::DeviceKernels::record_batchnorm_gradient_sums)>::value,
    "record_batchnorm_gradient_sums must be declared as a host-callable function");
static_assert(
    std::is_function<decltype(SushiAI::DeviceKernels::record_batchnorm_backward_dx)>::value,
    "record_batchnorm_backward_dx must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_blends)>::value,
              "record_blends must be declared as a host-callable function");
