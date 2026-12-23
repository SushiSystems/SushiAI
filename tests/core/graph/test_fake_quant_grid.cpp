/**************************************************************************/
/* test_fake_quant_grid.cpp                                               */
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
 * @file test_fake_quant_grid.cpp
 * @brief Tests that a fake quantisation's grid survives a node's attributes.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiAI/graph/fake_quant_grid.hpp>

using namespace SushiAI;

/** @brief Tests that every member of a grid is read back from the attributes it wrote. */
TEST(Small_FakeQuantGrid, TheAttributesHoldTheGrid)
{
    Graph::FakeQuantGrid grid;
    grid.q_min = 0;
    grid.q_max = 15;
    grid.zero_point = 7;
    grid.axis = Graph::QuantAxis::Trailing;
    grid.gradient_scale = 0.125;

    const Graph::FakeQuantGrid read =
        Graph::read_fake_quant_grid(Graph::fake_quant_attributes(grid));

    EXPECT_EQ(read.q_min, 0);
    EXPECT_EQ(read.q_max, 15);
    EXPECT_EQ(read.zero_point, 7);
    EXPECT_EQ(read.axis, Graph::QuantAxis::Trailing);
    EXPECT_EQ(read.gradient_scale, 0.125);
}
