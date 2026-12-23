/**************************************************************************/
/* compile_staged_batch_step.cpp                                          */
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
 * @file compile_staged_batch_step.cpp
 * @brief Checks at compile time that both steps are StagedBatchSteps and BatchSteps.
 * @author Mustafa Garip
 */

#include <functional>
#include <type_traits>
#include <utility>

#include <SushiAI/train/micro_batch_step.hpp>
#include <SushiAI/train/staged_batch_step.hpp>
#include <SushiAI/train/training_step.hpp>

using namespace SushiAI;

static_assert(std::is_base_of<Train::BatchStep, Train::StagedBatchStep>::value,
              "a StagedBatchStep is a BatchStep");
static_assert(std::is_base_of<Train::StagedBatchStep, Train::TrainingStep>::value,
              "a step of one update per batch stages its host work");
static_assert(std::is_base_of<Train::StagedBatchStep, Train::MicroBatchStep>::value,
              "a step of one update over several batches stages its host work");
static_assert(std::is_abstract<Train::StagedBatchStep>::value,
              "a StagedBatchStep is an interface");
static_assert(noexcept(std::declval<Train::StagedBatchStep&>().run_staged(
                  std::declval<const std::function<Status()>&>())),
              "run_staged is noexcept");
static_assert(noexcept(std::declval<const Train::StagedBatchStep&>().lead()), "lead is noexcept");
