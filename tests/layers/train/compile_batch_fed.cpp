/**************************************************************************/
/* compile_batch_fed.cpp                                                  */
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
 * @file compile_batch_fed.cpp
 * @brief Checks at compile time which objectives a batch feeds.
 * @author Mustafa Garip
 */

#include <type_traits>
#include <utility>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/train/batch_fed.hpp>
#include <SushiAI/train/distillation_objective.hpp>
#include <SushiAI/train/objective.hpp>

using namespace SushiAI;

static_assert(std::is_abstract<Train::BatchFed>::value, "a BatchFed is an interface");
static_assert(std::has_virtual_destructor<Train::BatchFed>::value,
              "a BatchFed is destroyed through the interface");
static_assert(std::is_base_of<Train::BatchFed, Train::CrossEntropyObjective>::value,
              "a cross entropy is fed by a batch");
static_assert(std::is_base_of<Train::BatchFed, Train::DistillationObjective>::value,
              "distillation is fed by a batch");
static_assert(noexcept(std::declval<const Train::Objective&>().batch_fed()),
              "batch_fed is noexcept");
