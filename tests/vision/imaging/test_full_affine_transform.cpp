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
 * @brief Tests the projective warp against its factors applied to a point one after another.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/full_affine_transform.hpp>
#include <support/imaging_images.hpp>
#include <tolerance.hpp>
#include "transform_fixtures.hpp"

using namespace SushiAI;
using namespace SushiAI::Vision::Imaging;
using SushiAI::Test::boxed_canvas;
using SushiAI::Test::copy_of;
using SushiAI::Test::expect_same_image;
using SushiAI::Test::make_flat_image;
using SushiAI::Test::require_value;

namespace
{
    /**
     * @brief Holds the absolute tolerance of a mapped point, in pixels: 32768 times the float
     *        unit roundoff, about 2e-3.
     *
     * The point is a product of six matrices, eighteen sums of three terms up to 512; each is off
     * by at most 512 u, and 32768 is 64 such errors.
     */
    constexpr double K_PIXEL_TOLERANCE = 32768.0 * TestSupport::unit_roundoff<float>();

    /** @brief Holds the seed whose perspective draws put a corner of a wide image behind. */
    constexpr std::uint64_t K_BEHIND_SEED = 1;

    /** @brief Holds the side of the image and the output of the cases behind the view. */
    constexpr std::int32_t K_WIDE_SIDE = 512;

    /** @brief Holds the seven draws of one warp. */
    struct WarpDraws
    {
        double scale;         /**< The scale. */
        double translate_x;   /**< The output x of the source centre. */
        double translate_y;   /**< The output y of the source centre. */
        double angle;         /**< The rotation, in radians. */
        double shear;         /**< The shear angle, in radians. */
        double perspective_x; /**< The perspective of x. */
        double perspective_y; /**< The perspective of y. */
    };

    /** @brief Makes the draws the order of the settings states: s, tx, ty, a, b, px, py. */
    WarpDraws replay_draws(const FullAffineSettings& settings, ImageSize output, Random& random)
    {
        const double radians = std::acos(-1.0) / 180.0;
        const AffineSettings& affine = settings.affine;

        WarpDraws draws{};
        draws.scale = random.uniform(1.0f - affine.scale, 1.0f + affine.scale);
        draws.translate_x = output.width * static_cast<double>(random.uniform(
                                               0.5f - affine.translate, 0.5f + affine.translate));
        draws.translate_y = output.height * static_cast<double>(random.uniform(
                                                0.5f - affine.translate, 0.5f + affine.translate));
        draws.angle = radians * random.uniform(-settings.degrees, settings.degrees);
        draws.shear = radians * random.uniform(-settings.shear, settings.shear);
        draws.perspective_x = random.uniform(-settings.perspective, settings.perspective);
        draws.perspective_y = random.uniform(-settings.perspective, settings.perspective);
        return draws;
    }

    /** @brief Maps a source point by the six steps of the warp, one after another. */
    std::array<double, 2> map_step_by_step(const WarpDraws& draws, ImageSize source, Point point)
    {
        const double x = point.x - source.width / 2.0;
        const double y = point.y - source.height / 2.0;
        const double depth = draws.perspective_x * x + draws.perspective_y * y + 1.0;
        const double sheared = x + std::tan(draws.shear) * y;
        const double turned_x = std::cos(draws.angle) * sheared - std::sin(draws.angle) * y;
        const double turned_y = std::sin(draws.angle) * sheared + std::cos(draws.angle) * y;
        return {draws.scale * turned_x / depth + draws.translate_x,
                draws.scale * turned_y / depth + draws.translate_y};
    }

    /** @brief Returns settings that use every factor and keep a small object in the output. */
    FullAffineSettings every_factor()
    {
        FullAffineSettings settings;
        settings.affine.scale = 0.2f;
        settings.affine.translate = 0.05f;
        settings.degrees = 30.0f;
        settings.shear = 10.0f;
        settings.perspective = 0.0005f;
        return settings;
    }

    /** @brief Returns settings that draw nothing but the largest perspective. */
    FullAffineSettings perspective_only()
    {
        FullAffineSettings settings;
        settings.affine.scale = 0.0f;
        settings.affine.translate = 0.0f;
        settings.affine.border_value = 7;
        settings.perspective = 0.01f;
        return settings;
    }

    /** @brief Returns a flat one-channel canvas at level 200. */
    SampleCanvas flat_canvas(ImageSize size)
    {
        SampleCanvas canvas;
        canvas.image = make_flat_image(size, 1, 200);
        canvas.original_size = size;
        canvas.loaded_size = size;
        return canvas;
    }

    /** @brief Returns the bounds of points: x1, y1, x2, y2. */
    std::array<double, 4> bounds_of(const std::vector<std::array<double, 2>>& points)
    {
        std::array<double, 4> bounds{points[0][0], points[0][1], points[0][0], points[0][1]};
        for (const std::array<double, 2>& point : points)
        {
            bounds[0] = std::min(bounds[0], point[0]);
            bounds[1] = std::min(bounds[1], point[1]);
            bounds[2] = std::max(bounds[2], point[0]);
            bounds[3] = std::max(bounds[3], point[1]);
        }

        return bounds;
    }

    /** @brief Checks the four edges of a box within K_PIXEL_TOLERANCE. */
    void expect_box_near(const PixelBox& actual, const std::array<double, 4>& expected)
    {
        EXPECT_NEAR(actual.x1, expected[0], K_PIXEL_TOLERANCE);
        EXPECT_NEAR(actual.y1, expected[1], K_PIXEL_TOLERANCE);
        EXPECT_NEAR(actual.x2, expected[2], K_PIXEL_TOLERANCE);
        EXPECT_NEAR(actual.y2, expected[3], K_PIXEL_TOLERANCE);
    }

    /** @brief Checks a vertex within K_PIXEL_TOLERANCE. */
    void expect_point_near(const Point& actual, const std::array<double, 2>& expected)
    {
        EXPECT_NEAR(actual.x, expected[0], K_PIXEL_TOLERANCE);
        EXPECT_NEAR(actual.y, expected[1], K_PIXEL_TOLERANCE);
    }

    /** @brief Names one setting outside its range. */
    struct RefusalRow
    {
        const char* name;            /**< The parameter's name. */
        FullAffineSettings settings; /**< Settings of which one is out of range. */
        const char* text;            /**< What the message names. */
    };

    /** @brief Runs each setting outside its range. */
    class Small_FullAffineRefusal : public ::testing::TestWithParam<RefusalRow>
    {
    };

    /** @brief Returns settings with the given half-ranges of the four projective draws. */
    FullAffineSettings with_ranges(float scale, float degrees, float shear, float perspective)
    {
        FullAffineSettings settings;
        settings.affine.scale = scale;
        settings.degrees = degrees;
        settings.shear = shear;
        settings.perspective = perspective;
        return settings;
    }
} // namespace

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

/** @brief Tests that a warp makes seven draws, also when every range is zero. */
TEST(Small_FullAffineTransform, AWarpMakesSevenDraws)
{
    auto turning = require_value(FullAffineTransform::make(every_factor(), {16, 16}));
    auto still = require_value(FullAffineTransform::make(with_ranges(0, 0, 0, 0), {16, 16}));
    SampleCanvas first = boxed_canvas({16, 16});
    SampleCanvas second = boxed_canvas({16, 16});
    Random random(7);
    Random replay(7);

    SA_EXPECT_OK(turning->apply(first, random));
    static_cast<void>(replay_draws(every_factor(), {16, 16}, replay));
    EXPECT_EQ(random, replay);

    SA_EXPECT_OK(still->apply(second, random));
    static_cast<void>(replay_draws(every_factor(), {16, 16}, replay));
    EXPECT_EQ(random, replay);
}

/** @brief Tests that a box alone becomes the bounds of its four mapped corners. */
TEST(Small_FullAffineTransform, ABoxBecomesTheBoundsOfItsFourMappedCorners)
{
    const ImageSize source{200, 160};
    const ImageSize output{512, 512};
    auto transform = require_value(FullAffineTransform::make(every_factor(), output));
    SampleCanvas canvas = flat_canvas(source);
    canvas.labels.add(4, PixelBox{60.0f, 80.0f, 100.0f, 120.0f});
    Random random(3);
    Random replay(3);

    SA_EXPECT_OK(transform->apply(canvas, random));

    const WarpDraws draws = replay_draws(every_factor(), output, replay);
    ASSERT_EQ(canvas.labels.size(), 1u);
    EXPECT_EQ(canvas.labels.classes()[0], 4);
    expect_box_near(canvas.labels.boxes()[0],
                    bounds_of({map_step_by_step(draws, source, Point{60.0f, 80.0f}),
                               map_step_by_step(draws, source, Point{100.0f, 80.0f}),
                               map_step_by_step(draws, source, Point{100.0f, 120.0f}),
                               map_step_by_step(draws, source, Point{60.0f, 120.0f})}));
}

/** @brief Tests that a polygon maps vertex by vertex and its bounds become the box. */
TEST(Small_FullAffineTransform, APolygonMapsEveryVertexAndGivesTheBox)
{
    const ImageSize source{200, 160};
    const ImageSize output{512, 512};
    auto transform = require_value(FullAffineTransform::make(every_factor(), output));
    SampleCanvas canvas = flat_canvas(source);
    canvas.labels.add(4, PixelBox{60.0f, 80.0f, 100.0f, 120.0f},
                      Polygon{Point{60.0f, 80.0f}, Point{100.0f, 90.0f}, Point{70.0f, 120.0f}});
    Random random(3);
    Random replay(3);

    SA_EXPECT_OK(transform->apply(canvas, random));

    const WarpDraws draws = replay_draws(every_factor(), output, replay);
    const std::vector<std::array<double, 2>> expected{
        map_step_by_step(draws, source, Point{60.0f, 80.0f}),
        map_step_by_step(draws, source, Point{100.0f, 90.0f}),
        map_step_by_step(draws, source, Point{70.0f, 120.0f})};
    ASSERT_EQ(canvas.labels.size(), 1u);
    ASSERT_EQ(canvas.labels.outlines()[0][0].size(), 3u);
    expect_point_near(canvas.labels.outlines()[0][0][0], expected[0]);
    expect_point_near(canvas.labels.outlines()[0][0][1], expected[1]);
    expect_point_near(canvas.labels.outlines()[0][0][2], expected[2]);
    expect_box_near(canvas.labels.boxes()[0], bounds_of(expected));
}

/** @brief Tests that the pixels move with the labels: a white square stays inside its box. */
TEST(Small_FullAffineTransform, PixelsMoveWithTheLabels)
{
    auto transform = require_value(FullAffineTransform::make(every_factor(), {64, 64}));
    SampleCanvas canvas;
    canvas.image = make_flat_image({32, 32}, 1, 0);
    for (std::int32_t y = 12; y < 20; ++y)
        std::fill_n(canvas.image.row(y) + 12, 8, std::uint8_t{255});
    canvas.labels.add(0, PixelBox{12.0f, 12.0f, 19.0f, 19.0f});
    Random random(3);

    SA_EXPECT_OK(transform->apply(canvas, random));

    // A level above 200 lies within 0.22 of a pixel of the square, whose points are 12 to 19.
    ASSERT_EQ(canvas.labels.size(), 1u);
    const PixelBox& box = canvas.labels.boxes()[0];
    int bright = 0;
    for (std::int32_t y = 0; y < 64; ++y)
        for (std::int32_t x = 0; x < 64; ++x)
            if (canvas.image.row(y)[x] > 200)
            {
                ++bright;
                EXPECT_TRUE(x > box.x1 - 0.5f && x < box.x2 + 0.5f) << "column " << x;
                EXPECT_TRUE(y > box.y1 - 0.5f && y < box.y2 + 0.5f) << "row " << y;
            }

    // The square covers 49 square pixels, and the least scale of 0.8 leaves 31 of them.
    EXPECT_GT(bright, 20);
}

/** @brief Tests that the area outside the source is the border in the image, void in the mask. */
TEST(Small_FullAffineTransform, TheAreaOutsideIsTheBorderInTheImageAndVoidInTheMask)
{
    auto transform = require_value(FullAffineTransform::make(every_factor(), {64, 64}));
    SampleCanvas canvas = flat_canvas({16, 16});
    Image mask = make_flat_image({16, 16}, 1, 3);
    canvas.mask = &mask;
    canvas.mask_void_value = 254;
    Random random(3);

    SA_EXPECT_OK(transform->apply(canvas, random));

    ASSERT_EQ(canvas.image.size(), (ImageSize{64, 64}));
    ASSERT_EQ(mask.size(), (ImageSize{64, 64}));
    EXPECT_EQ(canvas.image.row(0)[0], 114);
    EXPECT_EQ(mask.row(0)[0], 254);
    EXPECT_EQ(canvas.image.row(32)[32], 200);
    EXPECT_EQ(mask.row(32)[32], 3);
}

/** @brief Tests that a pixel behind the view takes the border and the void value. */
TEST(Small_FullAffineTransform, APixelBehindTheViewTakesTheBorder)
{
    const ImageSize wide{K_WIDE_SIDE, K_WIDE_SIDE};
    auto transform = require_value(FullAffineTransform::make(perspective_only(), wide));
    SampleCanvas canvas = flat_canvas(wide);
    Image mask = make_flat_image(wide, 1, 3);
    canvas.mask = &mask;
    canvas.mask_void_value = 254;
    Random random(K_BEHIND_SEED);
    Random replay(K_BEHIND_SEED);

    SA_EXPECT_OK(transform->apply(canvas, random));

    // The inverse depth of the last pixel is 1 - 255 (px + py), a negative number here.
    const WarpDraws draws = replay_draws(perspective_only(), wide, replay);
    ASSERT_LT(1.0 - 255.0 * (draws.perspective_x + draws.perspective_y), -1.0);
    EXPECT_EQ(canvas.image.row(511)[511], 7);
    EXPECT_EQ(mask.row(511)[511], 254);
    EXPECT_EQ(canvas.image.row(0)[0], 200);
    EXPECT_EQ(mask.row(0)[0], 3);
}

/** @brief Tests that an object with a corner or a vertex behind the view is dropped. */
TEST(Small_FullAffineTransform, AnObjectWithAPointBehindTheViewIsDropped)
{
    const ImageSize wide{K_WIDE_SIDE, K_WIDE_SIDE};
    auto transform = require_value(FullAffineTransform::make(perspective_only(), wide));
    SampleCanvas canvas = flat_canvas(wide);
    canvas.labels.add(0, PixelBox{0.0f, 0.0f, 512.0f, 512.0f});
    canvas.labels.add(1, PixelBox{0.0f, 0.0f, 262.0f, 262.0f},
                      Polygon{Point{0.0f, 0.0f}, Point{262.0f, 250.0f}, Point{250.0f, 262.0f}});
    canvas.labels.add(2, PixelBox{250.0f, 250.0f, 262.0f, 262.0f});
    Random random(K_BEHIND_SEED);
    Random replay(K_BEHIND_SEED);

    SA_EXPECT_OK(transform->apply(canvas, random));

    // The depth of the source's first corner is 1 - 256 (px + py).
    const WarpDraws draws = replay_draws(perspective_only(), wide, replay);
    ASSERT_LT(1.0 - 256.0 * (draws.perspective_x + draws.perspective_y), 0.0);
    EXPECT_EQ(canvas.labels.classes(), (std::vector<std::int32_t>{2}));
}

/** @brief Tests that a setting outside its range is refused by the check and by make. */
TEST_P(Small_FullAffineRefusal, ASettingOutsideItsRangeIsRefused)
{
    const RefusalRow& row = GetParam();

    SA_EXPECT_FAILURE(validate_full_affine(row.settings), StatusCode::InvalidDescription,
                      row.text);
    SA_EXPECT_FAILURE(FullAffineTransform::make(row.settings, {16, 16}),
                      StatusCode::InvalidDescription, row.text);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_FullAffineRefusal,
    ::testing::Values(RefusalRow{"Scale", with_ranges(1.0f, 0.0f, 0.0f, 0.0f), "scale"},
                      RefusalRow{"DegreesAbove", with_ranges(0.5f, 181.0f, 0.0f, 0.0f), "degrees"},
                      RefusalRow{"DegreesBelow", with_ranges(0.5f, -1.0f, 0.0f, 0.0f), "degrees"},
                      RefusalRow{"Shear", with_ranges(0.5f, 0.0f, 81.0f, 0.0f), "shear"},
                      RefusalRow{"Perspective", with_ranges(0.5f, 0.0f, 0.0f, 0.02f),
                                 "perspective"}),
    [](const ::testing::TestParamInfo<RefusalRow>& info) { return info.param.name; });

/** @brief Tests that the largest settings pass and an output without pixels is refused. */
TEST(Small_FullAffineTransform, MakeTakesTheLargestSettingsAndRefusesAnEmptyOutput)
{
    SA_EXPECT_OK(validate_full_affine(with_ranges(0.5f, 180.0f, 80.0f, 0.01f)));
    SA_EXPECT_FAILURE(FullAffineTransform::make(FullAffineSettings{}, {0, 16}),
                      StatusCode::InvalidDescription, "FullAffineTransform", "0x16");
}
