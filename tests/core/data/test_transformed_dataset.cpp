/**************************************************************************/
/* test_transformed_dataset.cpp                                           */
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
 * @file test_transformed_dataset.cpp
 * @brief Tests that a wrapped dataset publishes the transform's targets.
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
#include <SushiAI/data/transformed_dataset.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include "held_dataset.hpp"
#include <SushiAI/data/mixup_transform.hpp>
#include <SushiAI/data/target.hpp>

using namespace SushiAI;
using SushiAI::Test::require_value;

/** @brief Tests that MixUp over a dataset adds "soft_labels" and keeps its batches. */
TEST(Small_TransformedDataset, TheTransformAddsItsRole)
{
    HostExecutionBackend backend;
    auto mixup = require_value(Data::MixUpTransform::make(Data::MixUpSettings{}));

    auto wrapped = require_value(Data::TransformedDataset::make(
        DataTest::held_dataset(backend.engine(), 2, 0.0f), std::move(mixup), backend.engine(),
        3));

    EXPECT_EQ(wrapped->batch_count(), 2u);
    EXPECT_NE(Data::find_target(wrapped->targets(), "soft_labels"), nullptr);
}
