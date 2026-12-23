/**************************************************************************/
/* test_box_merger_choice.cpp                                             */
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
 * @file test_box_merger_choice.cpp
 * @brief Tests the fusion and the suppression box mergers.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/box_merger_choice.hpp>

using namespace SushiAI;
using Vision::Detect::BoxMerger;

namespace
{
    /** @brief Two views: overlapping boxes of class 0 and one box of class 1. */
    const std::vector<std::vector<float>> K_VIEWS = {
        {10, 10, 30, 30, 0.6f, 0, 50, 50, 70, 70, 0.5f, 1},
        {11, 10, 31, 30, 0.9f, 0},
    };

    /** @brief Returns what @p merger makes of @p views. */
    std::vector<float> merge(const BoxMerger& merger,
                             const std::vector<std::vector<float>>& views)
    {
        std::vector<float> merged;
        SA_EXPECT_OK(merger.merge(
            SushiRuntime::span<const std::vector<float>>(views.data(), views.size()), merged));
        return merged;
    }
} // namespace

/** @brief Tests that the fusion merger returns what fuse_weighted_boxes() returns. */
TEST(Small_BoxMergerChoice, FusionMergerRunsWeightedBoxFusion)
{
    std::vector<float> fused;
    SA_EXPECT_OK(Vision::Detect::fuse_weighted_boxes(
        SushiRuntime::span<const std::vector<float>>(K_VIEWS.data(), K_VIEWS.size()), {}, fused));

    EXPECT_EQ(merge(*Vision::Detect::make_fusion_box_merger(), K_VIEWS), fused);
}

/** @brief Tests that suppression keeps the best box of a class and every other class. */
TEST(Small_BoxMergerChoice, SuppressionMergerKeepsTheBestOfEachClass)
{
    const std::vector<float> expected = {11, 10, 31, 30, 0.9f, 0, 50, 50, 70, 70, 0.5f, 1};

    EXPECT_EQ(merge(*Vision::Detect::make_suppression_box_merger(0.5f), K_VIEWS), expected);
}

/** @brief Tests that the suppression merger writes no more rows than its limit. */
TEST(Small_BoxMergerChoice, SuppressionMergerHonoursTheLimit)
{
    const std::vector<float> expected = {11, 10, 31, 30, 0.9f, 0};

    EXPECT_EQ(merge(*Vision::Detect::make_suppression_box_merger(0.5f, 1), K_VIEWS), expected);
}

/** @brief Tests that a threshold outside [0, 1], a limit of 0 and a torn row are refused. */
TEST(Small_BoxMergerChoice, SuppressionMergerRefusesUnusableInputs)
{
    std::vector<float> merged;
    const std::vector<std::vector<float>> torn = {{1, 2, 3}};
    SA_EXPECT_FAILURE(Vision::Detect::make_suppression_box_merger(1.5f)->merge({}, merged),
                      StatusCode::InvalidDescription, "[0, 1]");
    SA_EXPECT_FAILURE(Vision::Detect::make_suppression_box_merger(0.5f, 0)->merge({}, merged),
                      StatusCode::InvalidDescription, "at least 1");
    SA_EXPECT_FAILURE(
        Vision::Detect::make_suppression_box_merger(0.5f)->merge(
            SushiRuntime::span<const std::vector<float>>(torn.data(), 1), merged),
        StatusCode::InvalidDescription, "whole rows");
}
