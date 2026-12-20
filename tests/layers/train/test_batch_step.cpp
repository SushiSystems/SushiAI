/**************************************************************************/
/* test_batch_step.cpp                                                    */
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
 * @file test_batch_step.cpp
 * @brief Tests the shape of the BatchStep interface and that both steps implement it.
 * @author Mustafa Garip
 * @see tests/layers/train/test_batch_step.md
 */

#include <type_traits>

#include <gtest/gtest.h>

#include <SushiAI/train/batch_step.hpp>
#include <SushiAI/train/micro_batch_step.hpp>
#include <SushiAI/train/training_step.hpp>

using namespace SushiAI;

namespace
{
    static_assert(std::is_abstract<Train::BatchStep>::value,
                  "a BatchStep is an interface and is never built on its own");
    static_assert(std::has_virtual_destructor<Train::BatchStep>::value,
                  "a step is destroyed through the interface");
    static_assert(std::is_base_of<Train::BatchStep, Train::TrainingStep>::value,
                  "a step of one update per batch is a BatchStep");
    static_assert(std::is_base_of<Train::BatchStep, Train::MicroBatchStep>::value,
                  "a step of one update over several batches is a BatchStep");
    static_assert(std::is_final<Train::TrainingStep>::value
                      && std::is_final<Train::MicroBatchStep>::value,
                  "each step is the last type of its line");
} // namespace

/** @brief Tests that the interface holds no data: it is the size of its table pointer. */
TEST(Small_BatchStep, TheInterfaceHoldsNoData)
{
    EXPECT_EQ(sizeof(Train::BatchStep), sizeof(void*));
}
