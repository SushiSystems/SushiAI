/**************************************************************************/
/* test_yolox_target_leaves.cpp                                           */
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
 * @file test_yolox_target_leaves.cpp
 * @brief Tests the arrays of the YOLOX loss built from a hand-made assignment.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/assignment.hpp>
#include <SushiAI/vision/detect/yolox/yolox_anchors.hpp>
#include <SushiAI/vision/detect/yolox/yolox_target_leaves.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Vision::Detect::Assignment;
    using SushiAI::Vision::Detect::Yolox::YoloxAnchors;
    using SushiAI::Vision::Detect::Yolox::YoloxGrid;
    using SushiAI::Vision::Detect::Yolox::YoloxTargetLeaves;
    using SushiAI::Vision::Detect::Yolox::build_yolox_anchors;
    using SushiAI::Vision::Detect::Yolox::build_yolox_target_leaves;

    /** @brief Returns the two cells of a 1 by 2 grid of stride 8. */
    YoloxAnchors two_cells()
    {
        const YoloxGrid grid{1, 2, 8};
        return build_yolox_anchors({&grid, 1});
    }

    /** @brief Returns one image whose second cell matched class 1, box [8, 0, 24, 16]. */
    Assignment second_cell_matched()
    {
        Assignment assignment;
        assignment.batch = 1;
        assignment.anchors = 2;
        assignment.num_classes = 2;
        assignment.foreground_mask = {0, 1};
        assignment.target_boxes = {0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 24.0f, 16.0f};
        assignment.target_scores = {0.0f, 0.0f, 0.0f, 0.5f};
        assignment.target_labels = {0, 1};
        assignment.target_indices = {0, 0};
        return assignment;
    }
} // namespace

/** @brief Tests that targets are in cells and every weight follows the matched cell. */
TEST(Small_YoloxTargetLeaves, WritesTheMatchedCellInCells)
{
    YoloxTargetLeaves leaves;

    ASSERT_TRUE(build_yolox_target_leaves(second_cell_matched(), two_cells(), {}, leaves).is_ok());

    EXPECT_EQ(leaves.grid, (std::vector<float>{0, 0, 1, 0}));
    EXPECT_EQ(leaves.box_targets, (std::vector<float>{0, 0, 1, 1, 1, 0, 3, 2}));
    EXPECT_EQ(leaves.box_mask, (std::vector<float>{0, 0, 0, 0, 1, 1, 1, 1}));
    EXPECT_EQ(leaves.box_weights, (std::vector<float>{0, 1}));
    EXPECT_EQ(leaves.objectness_targets, (std::vector<float>{0, 1}));
    EXPECT_EQ(leaves.objectness_weights, (std::vector<float>{1, 1}));
    EXPECT_EQ(leaves.class_targets, (std::vector<float>{0, 0, 0, 0.5f}));
    EXPECT_EQ(leaves.class_weights, (std::vector<float>{0, 0, 1, 1}));
    EXPECT_EQ(leaves.foreground_count, 1.0f);
    // Centre (2, 1) of a 2 by 2 box in the cell (1, 0).
    EXPECT_EQ(leaves.l1_targets[4], 1.0f);
    EXPECT_EQ(leaves.l1_targets[5], 1.0f);
    EXPECT_FLOAT_EQ(leaves.l1_targets[6], std::log(2.0f));
    EXPECT_FLOAT_EQ(leaves.l1_targets[7], std::log(2.0f));
}

/** @brief Tests that an image's weight scales each of its weights and no target. */
TEST(Small_YoloxTargetLeaves, AnImageWeightScalesTheWeights)
{
    const float weight = 0.5f;
    YoloxTargetLeaves leaves;

    ASSERT_TRUE(build_yolox_target_leaves(second_cell_matched(), two_cells(), {&weight, 1}, leaves)
                    .is_ok());

    EXPECT_EQ(leaves.objectness_weights, (std::vector<float>{0.5f, 0.5f}));
    EXPECT_EQ(leaves.box_weights, (std::vector<float>{0.0f, 0.5f}));
    EXPECT_EQ(leaves.class_targets[3], 0.5f);
    EXPECT_EQ(leaves.foreground_count, 1.0f);
}

/** @brief Tests that image weights for another batch are refused. */
TEST(Small_YoloxTargetLeaves, RefusesWeightsForAnotherBatch)
{
    const float weights[] = {1.0f, 1.0f};
    YoloxTargetLeaves leaves;

    SA_EXPECT_FAILURE(
        build_yolox_target_leaves(second_cell_matched(), two_cells(), {weights, 2}, leaves),
        StatusCode::InvalidDescription, "one weight each");
}

/** @brief Tests that each image of a batch takes its own weight, cells and matches. */
TEST(Small_YoloxTargetLeaves, EachImageTakesItsOwnWeightAndMatches)
{
    Assignment batch = second_cell_matched();
    batch.batch = 2;
    batch.foreground_mask = {0, 1, 1, 0};
    batch.target_boxes.insert(batch.target_boxes.end(), {0, 0, 8, 8, 0, 0, 0, 0});
    batch.target_scores.insert(batch.target_scores.end(), {0.25f, 0, 0, 0});
    const float weights[] = {1.0f, 0.5f};
    YoloxTargetLeaves leaves;

    ASSERT_TRUE(build_yolox_target_leaves(batch, two_cells(), {weights, 2}, leaves).is_ok());

    EXPECT_EQ(leaves.grid, (std::vector<float>{0, 0, 1, 0, 0, 0, 1, 0}));
    EXPECT_EQ(leaves.box_weights, (std::vector<float>{0, 1, 0.5f, 0}));
    EXPECT_EQ(leaves.objectness_weights, (std::vector<float>{1, 1, 0.5f, 0.5f}));
    EXPECT_EQ(leaves.class_targets, (std::vector<float>{0, 0, 0, 0.5f, 0.25f, 0, 0, 0}));
    EXPECT_EQ(leaves.foreground_count, 2.0f);
}

/** @brief Tests that a batch without a match divides by 1 and still reads every objectness. */
TEST(Small_YoloxTargetLeaves, ABatchWithoutAMatchDividesByOne)
{
    Assignment none = second_cell_matched();
    none.foreground_mask = {0, 0};
    YoloxTargetLeaves leaves;

    ASSERT_TRUE(build_yolox_target_leaves(none, two_cells(), {}, leaves).is_ok());

    EXPECT_EQ(leaves.foreground_count, 1.0f);
    EXPECT_EQ(leaves.objectness_weights, (std::vector<float>{1, 1}));
    EXPECT_EQ(leaves.box_weights, (std::vector<float>{0, 0}));
    EXPECT_EQ(leaves.class_targets, (std::vector<float>{0, 0, 0, 0}));
}

/** @brief Tests that an assignment over another count of cells is refused. */
TEST(Small_YoloxTargetLeaves, RefusesCellsTheAssignmentWasNotMadeOver)
{
    const YoloxGrid grid{1, 3, 8};
    YoloxTargetLeaves leaves;

    SA_EXPECT_FAILURE(build_yolox_target_leaves(second_cell_matched(),
                                                build_yolox_anchors({&grid, 1}), {}, leaves),
                      StatusCode::InvalidDescription, "2 cells", "3 strides");
}
