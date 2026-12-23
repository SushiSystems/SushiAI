/**************************************************************************/
/* test_flip_transform.cpp                                                */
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
 * @file test_flip_transform.cpp
 * @brief Tests what the flip stage mirrors.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/flip_transform.hpp>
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

/** @brief Tests that a certain flip mirrors the box about the vertical axis. */
TEST(Small_FlipTransform, ACertainFlipMirrorsTheBox)
{
    FlipSettings settings;
    settings.probability = 1.0f;
    auto transform = require_value(FlipTransform::make(settings));
    SampleCanvas canvas = boxed_canvas({16, 16});
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, random));

    EXPECT_FLOAT_EQ(canvas.labels.boxes()[0].x1, 11.0f);
    EXPECT_FLOAT_EQ(canvas.labels.boxes()[0].x2, 15.0f);
}

/** @brief Tests that a certain flip mirrors the mask with the image, resampling nothing. */
TEST(Small_FlipTransform, ACertainFlipMirrorsTheMask)
{
    FlipSettings settings;
    settings.probability = 1.0f;
    auto transform = require_value(FlipTransform::make(settings));
    SampleCanvas canvas = boxed_canvas({4, 4});
    Image mask({4, 4}, 1);
    for (std::size_t i = 0; i < mask.byte_count(); ++i)
        mask.data()[i] = static_cast<std::uint8_t>(i);
    canvas.mask = &mask;
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, random));

    ASSERT_EQ(mask.size(), (ImageSize{4, 4}));
    for (std::int32_t y = 0; y < 4; ++y)
        for (std::int32_t x = 0; x < 4; ++x)
            EXPECT_EQ(mask.row(y)[x], y * 4 + 3 - x) << "pixel " << y << ", " << x;
}
