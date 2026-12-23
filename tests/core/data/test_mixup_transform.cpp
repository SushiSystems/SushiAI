/**************************************************************************/
/* test_mixup_transform.cpp                                               */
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
 * @file test_mixup_transform.cpp
 * @brief Tests the soft labels and the blend of MixUp.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/data/mixup_transform.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include "held_dataset.hpp"
#include <SushiAI/data/target.hpp>

using namespace SushiAI;
using SushiAI::Test::require_value;

/** @brief Tests that every row's soft labels sum to 1 and its inputs lie between the pair's. */
TEST(Small_MixUpTransform, EachRowBlendsItsPair)
{
    HostExecutionBackend backend;
    auto transform = require_value(Data::MixUpTransform::make(Data::MixUpSettings{}));
    const Data::Batch source = DataTest::held_batch(backend.engine(), 0.0f);
    SA_ASSERT_OK_AND_ASSIGN(
        const std::vector<Data::TargetDescription> targets,
        transform->describe(DataTest::two_floats(), DataTest::two_classes()));
    SA_ASSERT_OK_AND_ASSIGN(Data::Batch out,
                            Data::allocate_batch(backend.engine(), DataTest::K_HELD_ROWS,
                                                 DataTest::two_floats(), targets));
    Data::BatchDraw draw;
    draw.seed = 7;

    SA_EXPECT_OK(transform->apply(source, draw, out));

    const Data::BatchTarget* const soft = Data::find_target(out.targets, "soft_labels");
    ASSERT_NE(soft, nullptr);
    const float* const weights = soft->values.data_as<float>();
    for (std::int64_t row = 0; row < DataTest::K_HELD_ROWS; ++row)
    {
        EXPECT_NEAR(weights[2 * row] + weights[2 * row + 1], 1.0f, 1e-5f);
        const float value = out.inputs.data_as<float>()[2 * row];
        EXPECT_GE(value, 0.0f);
        EXPECT_LE(value, 3.0f);
    }
}
