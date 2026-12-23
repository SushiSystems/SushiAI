/**************************************************************************/
/* test_augmix_transform.cpp                                              */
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
 * @file test_augmix_transform.cpp
 * @brief Tests what AugMix refuses and which copy it leaves clean.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/augmix_transform.hpp>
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

/** @brief Tests that a sample with boxes is refused, since a blend cannot follow warps. */
TEST(Small_AugMixTransform, ASampleWithBoxesIsRefused)
{
    auto transform = require_value(AugMixTransform::make(AugMixSettings{}));
    SampleCanvas canvas = boxed_canvas({16, 16});
    Random random(1);

    SA_EXPECT_FAILURE(transform->apply(canvas, random), StatusCode::Unsupported, "boxes");
}

/** @brief Tests that copy 0 is untouched when the first copy is kept clean. */
TEST(Small_AugMixTransform, TheKeptFirstCopyIsUntouched)
{
    AugMixSettings settings;
    settings.keep_first_copy = true;
    auto transform = require_value(AugMixTransform::make(settings));
    SampleCanvas canvas;
    canvas.image = counted_image({16, 16});
    const Image before = copy_of(canvas.image);
    Random random(1);

    SA_EXPECT_OK(transform->apply(canvas, random));

    expect_same_image(canvas.image, before);
}
