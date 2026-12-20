/**************************************************************************/
/* compile_gradient_transform.cpp                                         */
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
 * @file compile_gradient_transform.cpp
 * @brief Checks at compile time the shape of the gradient transform interface.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <string_view>
#include <type_traits>
#include <utility>

#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/gradient_transform.hpp>

using SushiAI::Optim::GradientTransform;

static_assert(std::is_abstract_v<GradientTransform>,
              "a gradient transform is an interface");
static_assert(std::has_virtual_destructor_v<GradientTransform>,
              "a transform is destroyed through the interface");
static_assert(std::is_same_v<decltype(std::declval<const GradientTransform&>().type_name()),
                             std::string_view>,
              "type_name returns the type a training file spells");
static_assert(noexcept(std::declval<const GradientTransform&>().type_name()),
              "type_name is noexcept");
static_assert(
    std::is_same_v<decltype(std::declval<GradientTransform&>().record(
                       std::declval<SushiBLAS::TaskRecorder&>())),
                   SushiAI::Result<std::size_t>>,
    "record returns the number of tasks or a failure");
static_assert(noexcept(std::declval<GradientTransform&>().record(
                  std::declval<SushiBLAS::TaskRecorder&>())),
              "record is noexcept");
static_assert(noexcept(std::declval<GradientTransform&>().before_replay(1.0f)),
              "before_replay is noexcept");
static_assert(
    std::is_same_v<decltype(std::declval<const GradientTransform&>().update_scale()),
                   const SushiBLAS::Tensor*>,
    "update_scale returns the factor of the update kernel, or null");
static_assert(noexcept(std::declval<const GradientTransform&>().update_scale()),
              "update_scale is noexcept");
