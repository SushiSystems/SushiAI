/**************************************************************************/
/* test_weighted_box_fusion.cpp                                           */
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
 * @file test_weighted_box_fusion.cpp
 * @brief Tests the fusion of the detections of several views.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/weighted_box_fusion.hpp>

using namespace SushiAI;
using Vision::Detect::fuse_weighted_boxes;
using Vision::Detect::WeightedBoxFusionOptions;

namespace
{
    using Views = std::vector<std::vector<float>>;

    /** @brief Returns the fusion of @p views at the default options. */
    std::vector<float> fuse(const Views& views)
    {
        std::vector<float> fused;
        SA_EXPECT_OK(fuse_weighted_boxes(
            SushiRuntime::span<const std::vector<float>>(views.data(), views.size()),
            WeightedBoxFusionOptions{}, fused));
        return fused;
    }

    /** @brief Checks @p actual against @p expected row by row. */
    void expect_rows(const std::vector<float>& actual, const std::vector<float>& expected)
    {
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t at = 0; at < expected.size(); ++at)
            EXPECT_NEAR(actual[at], expected[at], 1e-4f) << "value " << at;
    }
} // namespace

/** @brief Tests that one view keeps its overlapping boxes, highest score first. */
TEST(Small_WeightedBoxFusion, OneViewIsReturnedByScore)
{
    const Views views = {{10, 10, 30, 30, 0.6f, 0, 11, 10, 31, 30, 0.9f, 0}};

    expect_rows(fuse(views), {11, 10, 31, 30, 0.9f, 0, 10, 10, 30, 30, 0.6f, 0});
}

/** @brief Tests that overlapping boxes of two views become their score-weighted mean. */
TEST(Small_WeightedBoxFusion, OverlappingBoxesOfTwoViewsAreAveragedByScore)
{
    const Views views = {{10, 10, 30, 30, 0.8f, 0}, {12, 10, 32, 30, 0.6f, 0}};

    const float x1 = (0.8f * 10 + 0.6f * 12) / 1.4f;
    const float x2 = (0.8f * 30 + 0.6f * 32) / 1.4f;
    expect_rows(fuse(views), {x1, 10, x2, 30, 0.7f, 0});
}

/** @brief Tests that a box one of two views misses keeps half its score. */
TEST(Small_WeightedBoxFusion, ABoxOfOneViewOnlyLosesScore)
{
    const Views views = {{10, 10, 30, 30, 0.8f, 0}, {}};

    expect_rows(fuse(views), {10, 10, 30, 30, 0.4f, 0});
}

/** @brief Tests that boxes of different classes are not merged. */
TEST(Small_WeightedBoxFusion, ClassesDoNotMix)
{
    const Views views = {{10, 10, 30, 30, 0.8f, 0}, {10, 10, 30, 30, 0.6f, 1}};

    expect_rows(fuse(views), {10, 10, 30, 30, 0.4f, 0, 10, 10, 30, 30, 0.3f, 1});
}

/** @brief Tests that rows of the wrong length and unusable options are refused. */
TEST(Small_WeightedBoxFusion, RefusesUnusableInputs)
{
    std::vector<float> fused;
    const Views short_row = {{1, 2, 3, 4, 0.5f, 0, 1}};
    SA_EXPECT_FAILURE(
        fuse_weighted_boxes(SushiRuntime::span<const std::vector<float>>(short_row.data(), 1),
                            WeightedBoxFusionOptions{}, fused),
        StatusCode::InvalidDescription, "whole rows");

    WeightedBoxFusionOptions options;
    options.iou_threshold = 1.5f;
    SA_EXPECT_FAILURE(fuse_weighted_boxes({}, options, fused), StatusCode::InvalidDescription,
                      "[0, 1]");
    options = {};
    options.max_detections = 0;
    SA_EXPECT_FAILURE(fuse_weighted_boxes({}, options, fused), StatusCode::InvalidDescription,
                      "at least 1");
}
