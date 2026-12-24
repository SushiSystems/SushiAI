/**************************************************************************/
/* test_yolox_layout.cpp                                                  */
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
 * @file test_yolox_layout.cpp
 * @brief Tests the grids, strides and counts derived from the port extents of a YOLOX head.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/yolox/yolox_layout.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Vision::Detect::Yolox::YoloxLayout;
    using SushiAI::Vision::Detect::Yolox::YoloxPortExtents;
    using SushiAI::Vision::Detect::Yolox::derive_yolox_layout;

    /** @brief Returns the ports of a 2-image, 3-class level of @p height by @p width cells. */
    YoloxPortExtents level(std::int64_t height, std::int64_t width)
    {
        return YoloxPortExtents{{2, height, width, 3}, {2, height, width, 4},
                                {2, height, width, 1}};
    }

    /** @brief Derives the layout of @p levels over a 64 by 64 input. */
    auto derive(const std::vector<YoloxPortExtents>& levels)
    {
        return derive_yolox_layout(64, 64, {levels.data(), levels.size()});
    }
} // namespace

/** @brief Tests that each level's stride is the input over its grid, with the shared counts. */
TEST(Small_YoloxLayout, DerivesTheStrideOfEachLevel)
{
    SA_ASSERT_OK_AND_ASSIGN(const YoloxLayout layout, derive({level(8, 8), level(4, 4)}));

    ASSERT_EQ(layout.levels.size(), 2u);
    EXPECT_EQ(layout.levels[0].stride, 8);
    EXPECT_EQ(layout.levels[1].stride, 16);
    EXPECT_EQ(layout.levels[1].height, 4);
    EXPECT_EQ(layout.batch, 2);
    EXPECT_EQ(layout.classes, 3);
}

/** @brief Tests that a grid whose strides differ along H and W is refused, naming the level. */
TEST(Small_YoloxLayout, RefusesUnequalStrides)
{
    SA_EXPECT_FAILURE(derive({level(8, 4)}), StatusCode::InvalidDescription, "level 0");
}

/** @brief Tests that a box port of other than 4 channels is refused. */
TEST(Small_YoloxLayout, RefusesABoxPortOfAnotherWidth)
{
    YoloxPortExtents wrong = level(8, 8);
    wrong.boxes[3] = 5;

    SA_EXPECT_FAILURE(derive({wrong}), StatusCode::InvalidDescription, "box port", "5");
}

/** @brief Tests that a class count that differs from level 0 is refused. */
TEST(Small_YoloxLayout, RefusesAnotherClassCountPerLevel)
{
    YoloxPortExtents wrong = level(4, 4);
    wrong.classes[3] = 2;

    SA_EXPECT_FAILURE(derive({level(8, 8), wrong}), StatusCode::InvalidDescription, "level 1");
}
