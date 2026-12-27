/**************************************************************************/
/* test_elastic_transform.cpp                                             */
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
 * @file test_elastic_transform.cpp
 * @brief Tests that a zero displacement keeps the sample.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/elastic_transform.hpp>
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

namespace
{
    /** @brief Returns a canvas of 128 by 128 with one square polygon of side 16 at its centre. */
    SampleCanvas square_canvas()
    {
        SampleCanvas canvas = boxed_canvas({128, 128});
        canvas.labels = Labels();
        canvas.labels.add(1, PixelBox{56.0f, 56.0f, 72.0f, 72.0f},
                          Polygon{Point{56.0f, 56.0f}, Point{72.0f, 56.0f}, Point{72.0f, 72.0f},
                                  Point{56.0f, 72.0f}});
        return canvas;
    }

    /** @brief Returns twice the area of the triangle of three points; zero when they align. */
    float triangle_of(const Point& a, const Point& b, const Point& c)
    {
        return (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
    }
} // namespace

/** @brief Tests that an alpha of zero leaves every byte as it was. */
TEST(Small_ElasticTransform, ZeroAlphaKeepsTheImage)
{
    ElasticSettings settings;
    settings.alpha = 0.0f;
    auto transform = require_value(ElasticTransform::make(settings));
    SampleCanvas canvas = boxed_canvas({16, 16});
    const Image before = copy_of(canvas.image);
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, random));

    expect_same_image(canvas.image, before);
}

/** @brief Tests that an edge of a polygon is split at half a grid step and bends with the field. */
TEST(Small_ElasticTransform, PolygonEdgesBendWithTheField)
{
    // An edge of 16 is cut into ceil(16 / 1.5) = 11 pieces, and no point moves 40 pixels.
    auto transform = require_value(ElasticTransform::make(ElasticSettings{}));
    SampleCanvas canvas = square_canvas();
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, random));

    ASSERT_EQ(canvas.labels.size(), 1u);
    ASSERT_EQ(canvas.labels.outlines()[0].size(), 1u);
    const Polygon& outline = canvas.labels.outlines()[0][0];
    ASSERT_EQ(outline.size(), 44u);
    EXPECT_NE(triangle_of(outline[0], outline[5], outline[11]), 0.0f);
}

/** @brief Tests that the split of the edges alone leaves the box of a polygon as it was. */
TEST(Small_ElasticTransform, ZeroAlphaKeepsTheBoxOfAPolygon)
{
    ElasticSettings settings;
    settings.alpha = 0.0f;
    auto transform = require_value(ElasticTransform::make(settings));
    SampleCanvas canvas = square_canvas();
    Random random(7);

    SA_EXPECT_OK(transform->apply(canvas, random));

    ASSERT_EQ(canvas.labels.size(), 1u);
    EXPECT_EQ(canvas.labels.boxes()[0].x1, 56.0f);
    EXPECT_EQ(canvas.labels.boxes()[0].y1, 56.0f);
    EXPECT_EQ(canvas.labels.boxes()[0].x2, 72.0f);
    EXPECT_EQ(canvas.labels.boxes()[0].y2, 72.0f);
}
