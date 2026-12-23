/**************************************************************************/
/* test_aspect_pad_transform.cpp                                          */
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
 * @file test_aspect_pad_transform.cpp
 * @brief Tests the fit and padding of the aspect pad stage.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/aspect_pad_transform.hpp>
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

/** @brief Tests that a wide image in a square is padded above and below with the fill value. */
TEST(Small_AspectPadTransform, AWideImageIsPaddedAboveAndBelow)
{
    AspectPadSettings settings;
    settings.fill_value = 9;
    auto transform = require_value(AspectPadTransform::make(settings, {8, 8}));
    SampleCanvas canvas;
    canvas.image = make_flat_image({4, 8}, 3, 200);
    canvas.labels.add(0, PixelBox{0.0f, 0.0f, 8.0f, 4.0f});
    Random random(3);

    SA_EXPECT_OK(transform->apply(canvas, random));

    ASSERT_EQ(canvas.image.size(), (ImageSize{8, 8}));
    EXPECT_EQ(canvas.image.row(0)[0], 9);
    EXPECT_EQ(canvas.image.row(7)[0], 9);
    EXPECT_EQ(canvas.image.row(4)[0], 200);
    EXPECT_FLOAT_EQ(canvas.labels.boxes()[0].y1, 2.0f);
    EXPECT_FLOAT_EQ(canvas.labels.boxes()[0].y2, 6.0f);
}
