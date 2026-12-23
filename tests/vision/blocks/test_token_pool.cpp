/**************************************************************************/
/* test_token_pool.cpp                                                    */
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
 * @file test_token_pool.cpp
 * @brief Tests the mean TokenPool takes over the patch tokens.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/blocks/token_pool.hpp>
#include "host_state_support.hpp"

using namespace SushiAI;
using Vision::Blocks::TokenPool;
namespace SaTest = SushiAI::Test;

/** @brief Tests that the register token is left out of the mean. */
TEST(Small_BlockTokenPool, TheMeanLeavesTheRegistersOut)
{
    TokenPool pool;
    pool.registers = 1;

    const std::vector<double> y = SaTest::evaluate_module(
        pool, Shape{1, 3, 2}, {100.0, 100.0, 1.0, 2.0, 3.0, 4.0},
        [](const std::string&, const Shape&) { return std::vector<double>(); });

    EXPECT_EQ(y, (std::vector<double>{2.0, 3.0}));
}

/** @brief Tests that the output shape is one token width and a lone register is refused. */
TEST(Small_BlockTokenPool, TheShapeIsTheTokenWidth)
{
    TokenPool pool;
    pool.registers = 1;

    EXPECT_EQ(pool.output_shape(Shape{5, 8}).value(), (Shape{8}));
    SA_EXPECT_FAILURE(pool.output_shape(Shape{1, 8}).status(), StatusCode::InvalidDescription,
                      "more than 1 tokens");
}
