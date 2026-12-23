/**************************************************************************/
/* test_weighted_collator.cpp                                             */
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
 * @file test_weighted_collator.cpp
 * @brief Tests the sample weight role beside a task's roles.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/datasets/weighted_collator.hpp>
#include <SushiAI/config/input_normalise.hpp>
#include <SushiAI/vision/datasets/classification_collator.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision::Datasets;
namespace Imaging = SushiAI::Vision::Imaging;
using SushiAI::Test::require_value;

/** @brief Tests that the wrapper adds one float32 "sample_weight" role and keeps the task. */
TEST(Small_WeightedCollator, TheWeightRoleIsAdded)
{
    auto classes = require_value(ClassificationCollator::make(3, Config::InputNormalise{}));
    const std::size_t before = classes->targets().size();

    auto weighted = require_value(WeightedCollator::make(std::move(classes)));

    ASSERT_EQ(weighted->targets().size(), before + 1);
    EXPECT_EQ(weighted->targets().back().role, "sample_weight");
    EXPECT_EQ(weighted->targets().back().dtype, DType::Float32);
    EXPECT_EQ(weighted->task(), "classification");
}

/** @brief Tests that a second wrapper, which would write the role twice, is refused. */
TEST(Small_WeightedCollator, ATaskThatWritesTheRoleIsRefused)
{
    auto classes = require_value(ClassificationCollator::make(3, Config::InputNormalise{}));
    auto weighted = require_value(WeightedCollator::make(std::move(classes)));

    SA_EXPECT_FAILURE(WeightedCollator::make(std::move(weighted)).status(),
                      StatusCode::InvalidDescription, "sample_weight");
}
