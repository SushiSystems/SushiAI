/**************************************************************************/
/* test_augmix_jsd_objective.cpp                                          */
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
 * @file test_augmix_jsd_objective.cpp
 * @brief Tests what AugMix's consistency objective refuses and reports.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/augmix_jsd_objective.hpp>

using namespace SushiAI;
using SushiAI::Test::require_value;

/** @brief Tests that a batch that is no multiple of 3 is refused. */
TEST(Small_AugMixJsdObjective, ABatchThatIsNoMultipleOfThreeIsRefused)
{
    SA_EXPECT_FAILURE(Train::AugMixJsdObjective::make(8, 10, 12.0, DType::Float32, {}).status(),
                      StatusCode::InvalidDescription, "multiple of 3");
}

/** @brief Tests that the objective reports accuracy under its type's name. */
TEST(Small_AugMixJsdObjective, ItReportsAccuracy)
{
    auto objective =
        require_value(Train::AugMixJsdObjective::make(6, 10, 12.0, DType::Float32, {}));

    EXPECT_EQ(objective->name(), "augmix_jsd");
    ASSERT_EQ(objective->metric_names().size(), 1u);
    EXPECT_EQ(objective->metric_names()[0], "accuracy");
}
