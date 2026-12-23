/**************************************************************************/
/* test_cubic_sparsity.cpp                                                */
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
 * @file test_cubic_sparsity.cpp
 * @brief Tests the stages of the cubic pruning schedule.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/cubic_sparsity.hpp>

using namespace SushiAI;

/** @brief Tests that a schedule of one stage drops the whole share. */
TEST(Small_CubicSparsity, OneStageDropsTheWholeShare)
{
    SA_ASSERT_OK_AND_ASSIGN(const double share, Train::stage_sparsity(0.5, 1, 1));

    EXPECT_DOUBLE_EQ(share, 0.5);
}

/** @brief Tests that the stages of s (1 - (1 - k/n)^3) compose to s. */
TEST(Small_CubicSparsity, TheStagesComposeToTheShare)
{
    // Stage 1 of 2 drops 0.8 * 7/8 = 0.7; stage 2 drops 1 - 0.2 / 0.3 of the rest.
    SA_ASSERT_OK_AND_ASSIGN(const double first, Train::stage_sparsity(0.8, 1, 2));
    SA_ASSERT_OK_AND_ASSIGN(const double second, Train::stage_sparsity(0.8, 2, 2));

    EXPECT_NEAR(first, 0.7, 1e-12);
    EXPECT_NEAR(second, 1.0 / 3.0, 1e-12);
    EXPECT_NEAR((1.0 - first) * (1.0 - second), 0.2, 1e-12);
}

/** @brief Tests that a share or a stage outside its range is refused. */
TEST(Small_CubicSparsity, RefusesAShareOrStageOutsideItsRange)
{
    SA_EXPECT_FAILURE(Train::stage_sparsity(1.0, 1, 1), StatusCode::InvalidDescription,
                      "[0, 1)");
    SA_EXPECT_FAILURE(Train::stage_sparsity(0.5, 0, 2), StatusCode::InvalidDescription,
                      "stage 0");
    SA_EXPECT_FAILURE(Train::stage_sparsity(0.5, 3, 2), StatusCode::InvalidDescription,
                      "stage 3");
}
