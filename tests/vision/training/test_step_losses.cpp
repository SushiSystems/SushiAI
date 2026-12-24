/**************************************************************************/
/* test_step_losses.cpp                                                   */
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
 * @file test_step_losses.cpp
 * @brief Tests the lookup of a named term in the losses of a step.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiAI/vision/training/step_losses.hpp>

namespace
{
    using SushiAI::Vision::Training::StepLosses;
    using SushiAI::Vision::Training::StepTerm;
} // namespace

/** @brief Tests that a published term is read by name and an unknown name reads 0. */
TEST(Small_StepLosses, ReadsATermByNameAndZeroForAnUnknownOne)
{
    StepLosses losses;
    losses.terms = {StepTerm{"box", 1.5}, StepTerm{"classes", 2.5}};

    EXPECT_EQ(losses.value_of("classes"), 2.5);
    EXPECT_EQ(losses.value_of("objectness"), 0.0);
}
