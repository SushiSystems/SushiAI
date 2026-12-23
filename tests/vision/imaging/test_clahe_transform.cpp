/**************************************************************************/
/* test_clahe_transform.cpp                                               */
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
 * @file test_clahe_transform.cpp
 * @brief Tests what CLAHE refuses and that it draws from its generator alone.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/clahe_transform.hpp>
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

/** @brief Tests that a tile count of zero is refused. */
TEST(Small_ClaheTransform, ZeroTilesAreRefused)
{
    ClaheSettings settings;
    settings.tiles = 0;

    SA_EXPECT_FAILURE(ClaheTransform::make(settings).status(), StatusCode::InvalidDescription,
                      "tiles");
}

/** @brief Tests that one seed gives the same bytes twice. */
TEST(Small_ClaheTransform, OneSeedGivesOneImage)
{
    auto transform = require_value(ClaheTransform::make(ClaheSettings{}));
    Image first = counted_image({32, 32});
    Image second = counted_image({32, 32});
    Random a(5);
    Random b(5);

    SA_EXPECT_OK(transform->apply(first, a));
    SA_EXPECT_OK(transform->apply(second, b));

    expect_same_image(first, second);
}
