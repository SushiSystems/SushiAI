/**************************************************************************/
/* compile_detection_loss_kernels.cpp                                     */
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
 * @file compile_detection_loss_kernels.cpp
 * @brief Checks at compile time that detection_loss_kernels.hpp declares its launchers on the host.
 * @author Mustafa Garip
 */

#include <type_traits>
#include <SushiAI/device_kernels/detection_loss_kernels.hpp>

static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_free_box_loss)>::value,
              "record_free_box_loss must be declared as a host-callable function");
static_assert(
    std::is_function<decltype(SushiAI::DeviceKernels::record_free_box_loss_backward)>::value,
    "record_free_box_loss_backward must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_logistic_loss)>::value,
              "record_logistic_loss must be declared as a host-callable function");
static_assert(
    std::is_function<decltype(SushiAI::DeviceKernels::record_logistic_loss_backward)>::value,
    "record_logistic_loss_backward must be declared as a host-callable function");
