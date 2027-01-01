/**************************************************************************/
/* test_anchor_slot.cpp                                                   */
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
 * @file test_anchor_slot.cpp
 * @brief Tests that an anchor slot survives the attributes of its node.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiAI/graph/anchor_slot.hpp>

using namespace SushiAI;

/** @brief Tests that every member of a slot is read back from the attributes it wrote. */
TEST(Small_AnchorSlot, TheAttributesHoldTheSlot)
{
    Graph::AnchorSlot slot;
    slot.slot = 2;
    slot.coding = Graph::AnchorCoding::Offset;
    slot.scale_xy = 1.05;
    slot.stride_x = 8.0;
    slot.stride_y = 16.0;
    slot.anchor_width = 12.5;
    slot.anchor_height = 33.0;

    const Graph::AnchorSlot read = Graph::read_anchor_slot(Graph::anchor_slot_attributes(slot));

    EXPECT_EQ(read.slot, 2);
    EXPECT_EQ(read.coding, Graph::AnchorCoding::Offset);
    EXPECT_EQ(read.scale_xy, 1.05);
    EXPECT_EQ(read.stride_x, 8.0);
    EXPECT_EQ(read.stride_y, 16.0);
    EXPECT_EQ(read.anchor_width, 12.5);
    EXPECT_EQ(read.anchor_height, 33.0);
}
