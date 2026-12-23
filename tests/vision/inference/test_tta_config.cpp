/**************************************************************************/
/* test_tta_config.cpp                                                    */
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
 * @file test_tta_config.cpp
 * @brief Tests the checks and the view sizes of test-time augmentation.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/inference/tta_config.hpp>

using namespace SushiAI;
using Vision::Imaging::ImageSize;
using Vision::Inference::TTAConfig;

/** @brief Tests that mirroring doubles the views of the scales. */
TEST(Small_TTAConfig, MirroringDoublesTheViews)
{
    TTAConfig config;
    config.scales = {0.83f, 1.0f, 1.17f};
    EXPECT_EQ(Vision::Inference::count_views(config), 6u);
    config.horizontal_flip = false;
    EXPECT_EQ(Vision::Inference::count_views(config), 3u);
}

/** @brief Tests that a config with no usable view is refused. */
TEST(Small_TTAConfig, RefusesUnusableViews)
{
    TTAConfig config;
    config.scales.clear();
    SA_EXPECT_FAILURE(Vision::Inference::check_tta_config(config),
                      StatusCode::InvalidDescription, "at least one scale");
    config.scales = {0.0f};
    SA_EXPECT_FAILURE(Vision::Inference::check_tta_config(config),
                      StatusCode::InvalidDescription, "above 0");
    config.scales = {1.0f};
    config.stride = 0;
    SA_EXPECT_FAILURE(Vision::Inference::check_tta_config(config),
                      StatusCode::InvalidDescription, "stride");
}

/** @brief Tests that scale 1 keeps the size and other scales round to the stride. */
TEST(Small_TTAConfig, ScaledSizesAreMultiplesOfTheStride)
{
    using Vision::Inference::scaled_view_size;
    EXPECT_TRUE(scaled_view_size({28, 28}, 1.0f, 32) == (ImageSize{28, 28}));
    EXPECT_TRUE(scaled_view_size({640, 640}, 0.83f, 32) == (ImageSize{544, 544}));
    EXPECT_TRUE(scaled_view_size({640, 640}, 1.17f, 32) == (ImageSize{736, 736}));
    EXPECT_TRUE(scaled_view_size({16, 64}, 0.5f, 32) == (ImageSize{32, 32}));
}
