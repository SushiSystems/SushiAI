/**************************************************************************/
/* test_grid_mask_transform.cpp                                           */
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
 * @file test_grid_mask_transform.cpp
 * @brief Tests that a grid mask covers part of the image.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/grid_mask_transform.hpp>
#include <support/imaging_images.hpp>
#include "transform_fixtures.hpp"

using namespace SushiAI;
using namespace SushiAI::Vision::Imaging;
using SushiAI::Test::boxed_canvas;
using SushiAI::Test::copy_of;
using SushiAI::Test::count_bytes;
using SushiAI::Test::counted_image;
using SushiAI::Test::expect_same_image;
using SushiAI::Test::make_flat_image;
using SushiAI::Test::require_value;

/** @brief Tests that some bytes become the mask's value and some are kept. */
TEST(Small_GridMaskTransform, PartOfTheImageIsMasked)
{
    GridMaskSettings settings;
    settings.value = 0;
    auto transform = require_value(GridMaskTransform::make(settings));
    Image image = make_flat_image({32, 32}, 3, 200);
    Random random(7);

    SA_EXPECT_OK(transform->apply(image, random));

    const std::size_t masked = count_bytes(image, 0);
    EXPECT_GT(masked, 0u);
    EXPECT_EQ(masked + count_bytes(image, 200), image.byte_count());
    EXPECT_LT(masked, image.byte_count());
}
