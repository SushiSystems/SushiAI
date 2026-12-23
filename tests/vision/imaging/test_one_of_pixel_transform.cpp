/**************************************************************************/
/* test_one_of_pixel_transform.cpp                                        */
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
 * @file test_one_of_pixel_transform.cpp
 * @brief Tests that exactly one of the choices runs.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/one_of_pixel_transform.hpp>
#include <SushiAI/vision/imaging/coarse_dropout_transform.hpp>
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

/** @brief Returns a dropout that fills the whole image with @p value. */
std::unique_ptr<PixelTransform> fill_with(std::uint8_t value)
{
    CoarseDropoutSettings settings;
    settings.holes_max = 1;
    settings.side_min = 1.0f;
    settings.side_max = 1.0f;
    settings.value = value;
    return require_value(CoarseDropoutTransform::make(settings));
}

/** @brief Tests that the image holds one choice's value alone, and both are drawn. */
TEST(Small_OneOfPixelTransform, EachImageTakesOneChoice)
{
    std::vector<std::unique_ptr<PixelTransform>> choices;
    choices.push_back(fill_with(10));
    choices.push_back(fill_with(20));
    auto transform = require_value(OneOfPixelTransform::make(std::move(choices)));
    std::size_t tens = 0;
    Random random(11);
    for (int i = 0; i < 64; ++i)
    {
        Image image = make_flat_image({4, 4}, 3, 0);

        SA_EXPECT_OK(transform->apply(image, random));

        const std::size_t ten = count_bytes(image, 10);
        EXPECT_TRUE(ten == image.byte_count() ||
                    count_bytes(image, 20) == image.byte_count());
        tens += ten == image.byte_count() ? 1 : 0;
    }
    EXPECT_GT(tens, 0u);
    EXPECT_LT(tens, 64u);
}
