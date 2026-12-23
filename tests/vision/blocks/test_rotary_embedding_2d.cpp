/**************************************************************************/
/* test_rotary_embedding_2d.cpp                                           */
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
 * @file test_rotary_embedding_2d.cpp
 * @brief Tests the grid RotaryEmbedding2D reads and the turn of its patch tokens.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/rotary_turn.hpp>
#include <SushiAI/vision/blocks/rotary_embedding_2d.hpp>
#include "host_state_support.hpp"

using namespace SushiAI;
using Vision::Blocks::RotaryEmbedding2D;
namespace SaTest = SushiAI::Test;

/** @brief Tests that a square count of patch tokens reads as its side per row. */
TEST(Small_BlockRotaryEmbedding2D, ASquareGridIsReadFromTheTokenCount)
{
    RotaryEmbedding2D positions;
    positions.registers = 1;

    EXPECT_EQ(positions.columns_of(10, 4).value(), 3);
}

/** @brief Tests that a stated grid width is read and a count it does not divide is refused. */
TEST(Small_BlockRotaryEmbedding2D, AStatedWidthDividesThePatches)
{
    RotaryEmbedding2D positions;
    positions.grid_width = 4;

    EXPECT_EQ(positions.columns_of(12, 4).value(), 4);
    SA_EXPECT_FAILURE(positions.columns_of(10, 4).status(), StatusCode::InvalidDescription,
                      "do not fill a grid");
}

/** @brief Tests that a count that is no square and a group width of six are refused. */
TEST(Small_BlockRotaryEmbedding2D, AnUnfillableGridAndAnOddGroupAreRefused)
{
    const RotaryEmbedding2D positions;

    SA_EXPECT_FAILURE(positions.columns_of(3, 4).status(), StatusCode::InvalidDescription,
                      "do not fill a grid");
    SA_EXPECT_FAILURE(positions.columns_of(4, 6).status(), StatusCode::InvalidDescription,
                      "multiple of 4");
}

/** @brief Tests that a register keeps its value and the last patch turns by y = x = 1. */
TEST(Small_BlockRotaryEmbedding2D, TheRegisterTokensDoNotTurn)
{
    RotaryEmbedding2D positions;
    positions.registers = 1;
    const std::vector<double> x = SaTest::ramp(5 * 4);

    const std::vector<double> y = SaTest::evaluate_module(
        positions, Shape{1, 5, 4}, x,
        [](const std::string&, const Shape&) { return std::vector<double>(); });

    ASSERT_EQ(y.size(), x.size());
    for (std::size_t at = 0; at < 4; ++at)
        EXPECT_EQ(y[at], x[at]) << "element " << at;
    // Row 4 is patch (1, 1): pair 0 turns by y, pair 1 by x, each at angle 1.
    const double angle = NN::rotary_angle(1, 0, 1);
    for (std::size_t pair = 0; pair < 2; ++pair)
    {
        const double a = x[16 + pair];
        const double b = x[16 + 2 + pair];
        EXPECT_NEAR(y[16 + pair], a * std::cos(angle) - b * std::sin(angle), 1e-12);
        EXPECT_NEAR(y[16 + 2 + pair], b * std::cos(angle) + a * std::sin(angle), 1e-12);
    }
}
