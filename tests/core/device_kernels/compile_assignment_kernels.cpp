/**************************************************************************/
/* compile_assignment_kernels.cpp                                         */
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
 * @file compile_assignment_kernels.cpp
 * @brief Checks at compile time that assignment_kernels.hpp declares its launchers on the host.
 * @author Mustafa Garip
 */

#include <type_traits>
#include <SushiAI/device_kernels/assignment_kernels.hpp>

static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_prediction_decode)>::value,
              "record_prediction_decode must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_candidate_lists)>::value,
              "record_candidate_lists must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_candidate_picks)>::value,
              "record_candidate_picks must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_contest_settling)>::value,
              "record_contest_settling must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_owner_metrics)>::value,
              "record_owner_metrics must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_target_scores)>::value,
              "record_target_scores must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_score_divisor)>::value,
              "record_score_divisor must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_class_leaf)>::value,
              "record_class_leaf must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_image_weight_leaf)>::value,
              "record_image_weight_leaf must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_box_leaves)>::value,
              "record_box_leaves must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_distance_leaves)>::value,
              "record_distance_leaves must be declared as a host-callable function");
static_assert(std::is_function<decltype(SushiAI::DeviceKernels::record_distribution_leaf)>::value,
              "record_distribution_leaf must be declared as a host-callable function");
