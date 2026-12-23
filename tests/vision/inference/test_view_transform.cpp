/**************************************************************************/
/* test_view_transform.cpp                                                */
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
 * @file test_view_transform.cpp
 * @brief Tests the views of test-time augmentation and their restoring.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/inference/view_transform.hpp>

using namespace SushiAI;
using Vision::Imaging::ImageSize;
using Vision::Inference::ImageBatch;

/** @brief Tests that a mirrored view of the same size reverses the columns only. */
TEST(Small_ViewTransform, MirrorsTheColumnsOfEachImage)
{
    const std::vector<float> pixels = {1, 10, 2, 20, 3, 30, 4, 40, 5, 50, 6, 60};
    const ImageBatch images{SushiRuntime::span<const float>(pixels.data(), pixels.size()), 2,
                            ImageSize{1, 3}, 2};
    std::vector<float> view;

    SA_EXPECT_OK(Vision::Inference::make_view(images, ImageSize{1, 3}, true, view));

    EXPECT_EQ(view, (std::vector<float>{3, 30, 2, 20, 1, 10, 6, 60, 5, 50, 4, 40}));
}

/** @brief Tests that values that are not the stated images are refused. */
TEST(Small_ViewTransform, RefusesValuesThatAreNotItsImages)
{
    const std::vector<float> pixels(5, 0.0f);
    const ImageBatch images{SushiRuntime::span<const float>(pixels.data(), pixels.size()), 1,
                            ImageSize{2, 3}, 1};
    std::vector<float> view;

    SA_EXPECT_FAILURE(Vision::Inference::make_view(images, ImageSize{2, 3}, false, view),
                      StatusCode::InvalidDescription, "are not");
}

/** @brief Tests that rows of a view go back to the pixels of the image. */
TEST(Small_ViewTransform, RestoresRowsToTheImage)
{
    std::vector<float> plain = {4, 2, 10, 8, 0.9f, 1};
    std::vector<float> mirrored = plain;

    Vision::Inference::restore_view_rows(plain, {32, 64}, {16, 32}, false);
    Vision::Inference::restore_view_rows(mirrored, {32, 64}, {16, 32}, true);

    EXPECT_EQ(plain, (std::vector<float>{2, 1, 5, 4, 0.9f, 1}));
    EXPECT_EQ(mirrored, (std::vector<float>{27, 1, 30, 4, 0.9f, 1}));
}

/** @brief Tests that the map of a mirrored view is mirrored back. */
TEST(Small_ViewTransform, RestoresTheMapOfAMirroredView)
{
    const std::vector<float> map = {1, 3};
    std::vector<float> restored;

    Vision::Inference::restore_view_map(SushiRuntime::span<const float>(map.data(), map.size()),
                                        {1, 2}, 1, {1, 2}, true, restored);

    EXPECT_EQ(restored, (std::vector<float>{3, 1}));
}
