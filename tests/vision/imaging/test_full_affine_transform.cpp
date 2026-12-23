/**************************************************************************/
/* test_full_affine_transform.cpp                                         */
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
 * @file test_full_affine_transform.cpp
 * @brief Tests the zero ranges of the full affine stage.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/full_affine_transform.hpp>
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

/** @brief Tests that zero ranges keep every byte and box. */
TEST(Small_FullAffineTransform, ZeroRangesKeepTheSample)
{
    FullAffineSettings settings;
    settings.affine.scale = 0.0f;
    settings.affine.translate = 0.0f;
    auto transform = require_value(FullAffineTransform::make(settings, {16, 16}));
    SampleCanvas canvas = boxed_canvas({16, 16});
    const Image before = copy_of(canvas.image);
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, random));

    expect_same_image(canvas.image, before);
    EXPECT_FLOAT_EQ(canvas.labels.boxes()[0].x2, 5.0f);
}
