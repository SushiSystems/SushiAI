/**************************************************************************/
/* test_transform_table.cpp                                               */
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
 * @file test_transform_table.cpp
 * @brief Tests that every row of the table is found by its own type.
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
#include <SushiAI/vision/datasets/transform_table.hpp>
#include <SushiRuntime/core/span.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision::Datasets;
namespace Imaging = SushiAI::Vision::Imaging;
using SushiAI::Test::require_value;

/** @brief Tests that find_transform returns each row for its type and null for another. */
TEST(Small_TransformTable, EveryRowIsFoundByItsType)
{
    std::size_t rows = 0;
    for (const SushiRuntime::span<const TransformEntry> family : transform_table())
    {
        for (const TransformEntry& row : family)
        {
            EXPECT_EQ(find_transform(row.type), &row) << row.type;
            EXPECT_NE(row.make, nullptr) << row.type;
            ++rows;
        }
    }

    EXPECT_GT(rows, 20u);
    EXPECT_EQ(find_transform("sepia"), nullptr);
}
