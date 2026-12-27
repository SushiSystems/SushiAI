/**************************************************************************/
/* test_yolox_anchors.cpp                                                 */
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
 * @file test_yolox_anchors.cpp
 * @brief Tests the joined cells of the levels of a YOLOX head.
 * @author Mustafa Garip
 */

#include <array>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/yolox/yolox_anchors.hpp>

namespace
{
    using SushiAI::Vision::Detect::Yolox::YoloxAnchors;
    using SushiAI::Vision::Detect::Yolox::YoloxGrid;
    using SushiAI::Vision::Detect::Yolox::build_yolox_anchors;
} // namespace

/** @brief Tests that cells run row by row, level after level, with their centres and strides. */
TEST(Small_YoloxAnchors, ListsCellsRowByRowLevelAfterLevel)
{
    const std::array<YoloxGrid, 2> levels = {YoloxGrid{2, 2, 8}, YoloxGrid{1, 1, 16}};

    const YoloxAnchors anchors = build_yolox_anchors(levels);

    EXPECT_EQ(anchors.grid,
              (std::vector<float>{0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f}));
    EXPECT_EQ(anchors.centres, (std::vector<float>{4.0f, 4.0f, 12.0f, 4.0f, 4.0f, 12.0f, 12.0f,
                                                   12.0f, 8.0f, 8.0f}));
    EXPECT_EQ(anchors.strides, (std::vector<float>{8.0f, 8.0f, 8.0f, 8.0f, 16.0f}));
}

/** @brief Tests that a level without a column or without a stride stops the process. */
TEST(Medium_YoloxAnchors, StopsOnALevelWithoutCellsOrStride)
{
    const std::array<YoloxGrid, 1> empty = {YoloxGrid{2, 0, 8}};
    const std::array<YoloxGrid, 1> still = {YoloxGrid{2, 2, 0}};

    SA_EXPECT_FATAL(static_cast<void>(build_yolox_anchors(empty)), "build_yolox_anchors",
                    "2 by 0");
    SA_EXPECT_FATAL(static_cast<void>(build_yolox_anchors(still)), "build_yolox_anchors",
                    "stride 0");
}
