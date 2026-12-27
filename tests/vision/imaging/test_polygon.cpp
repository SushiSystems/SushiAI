/**************************************************************************/
/* test_polygon.cpp                                                       */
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
 * @file test_polygon.cpp
 * @brief Tests the moves, the clip, the subdivision and the visible box of a polygon.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/polygon.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision::Imaging;

namespace
{
    /** @brief Holds the image of the visible-part cases: 80 rows by 100 columns. */
    constexpr ImageSize K_IMAGE{80, 100};

    /** @brief Holds how many lines per pixel measure_visible_area sums. */
    constexpr int K_LINES_PER_PIXEL = 1024;

    /**
     * @brief Holds the largest error of measure_visible_area, in square pixels.
     *
     * Along y the width of a convex region rises, then falls, so its total variation is at most
     * twice the image's width; the midpoint rule errs by at most that times the line spacing.
     */
    constexpr double K_AREA_TOLERANCE = 2.0 * K_IMAGE.width / K_LINES_PER_PIXEL;

    /** @brief Checks a polygon against expected vertices, x then y, exactly. */
    void expect_polygon(const Polygon& actual, const std::vector<float>& expected)
    {
        ASSERT_EQ(actual.size() * 2, expected.size());
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            EXPECT_EQ(actual[i].x, expected[2 * i]) << "point " << i;
            EXPECT_EQ(actual[i].y, expected[2 * i + 1]) << "point " << i;
        }
    }

    /** @brief Checks the four edges of a box, exactly. */
    void expect_box(const PixelBox& actual, float x1, float y1, float x2, float y2)
    {
        EXPECT_EQ(actual.x1, x1);
        EXPECT_EQ(actual.y1, y1);
        EXPECT_EQ(actual.x2, x2);
        EXPECT_EQ(actual.y2, y2);
    }

    /** @brief Returns the square with corners (0, 0) and (4, 4), clockwise from the origin. */
    Polygon make_square()
    {
        return Polygon{Point{0.0f, 0.0f}, Point{4.0f, 0.0f}, Point{4.0f, 4.0f}, Point{0.0f, 4.0f}};
    }

    /** @brief Returns the area a polygon encloses, by the shoelace formula. */
    double area_of(const Polygon& polygon)
    {
        double twice = 0.0;
        for (std::size_t i = 0; i < polygon.size(); ++i)
        {
            const Point& a = polygon[i];
            const Point& b = polygon[(i + 1) % polygon.size()];
            twice += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
        }

        return std::abs(twice) / 2.0;
    }

    /**
     * @brief Returns the area of a convex polygon inside K_IMAGE, summed line by line.
     *
     * The integral of the polygon's indicator over the image, by the midpoint rule; it clips
     * nothing, so it is an oracle for the clip.
     */
    double measure_visible_area(const Polygon& polygon)
    {
        double area = 0.0;
        for (int line = 0; line < K_IMAGE.height * K_LINES_PER_PIXEL; ++line)
        {
            const double y = (line + 0.5) / K_LINES_PER_PIXEL;
            double left = K_IMAGE.width;
            double right = 0.0;
            for (std::size_t i = 0; i < polygon.size(); ++i)
            {
                const Point& a = polygon[i];
                const Point& b = polygon[(i + 1) % polygon.size()];
                if ((a.y < y) == (b.y < y))
                    continue;

                const double x = a.x + (y - a.y) / (double(b.y) - a.y) * (double(b.x) - a.x);
                left = std::min(left, std::max(x, 0.0));
                right = std::max(right, std::min(x, double(K_IMAGE.width)));
            }

            area += std::max(right - left, 0.0) / K_LINES_PER_PIXEL;
        }

        return area;
    }

    /** @brief Checks that a polygon has no vertex outside K_IMAGE. */
    void expect_inside_the_image(const Polygon& polygon)
    {
        for (const Point& point : polygon)
        {
            EXPECT_TRUE(point.x >= 0.0f && point.x <= 100.0f) << "x " << point.x;
            EXPECT_TRUE(point.y >= 0.0f && point.y <= 80.0f) << "y " << point.y;
        }
    }

    /** @brief Returns a triangle around the image's origin: (0, 0) lies inside it. */
    Polygon make_triangle_around_the_origin()
    {
        return Polygon{Point{-40.0f, -40.0f}, Point{70.0f, -30.0f}, Point{-30.0f, 60.0f}};
    }

    /** @brief Names one convex polygon the area property is checked on. */
    struct ConvexCase
    {
        const char* name; /**< The parameter's name. */
        Polygon polygon;  /**< The polygon, in pixels of K_IMAGE. */
    };

    /** @brief Holds the convex polygons that cross K_IMAGE in different ways. */
    class Small_ImagingPolygonClippedArea : public ::testing::TestWithParam<ConvexCase>
    {
    };
} // namespace

/** @brief Tests that a polygon wholly inside the image comes back vertex for vertex. */
TEST(Small_ImagingPolygon, ClipLeavesAPolygonInsideTheImageAlone)
{
    const Polygon inside{Point{10.0f, 20.0f}, Point{50.0f, 25.0f}, Point{30.0f, 60.0f}};

    expect_polygon(clip_polygon(inside, K_IMAGE), {10.0f, 20.0f, 50.0f, 25.0f, 30.0f, 60.0f});
}

/** @brief Tests that vertices on the border are inside, so the image's own outline stays. */
TEST(Small_ImagingPolygon, ClipCountsTheBorderAsInside)
{
    const Polygon border{Point{0.0f, 0.0f}, Point{100.0f, 0.0f}, Point{100.0f, 80.0f},
                         Point{0.0f, 80.0f}};

    expect_polygon(clip_polygon(border, K_IMAGE),
                   {0.0f, 0.0f, 100.0f, 0.0f, 100.0f, 80.0f, 0.0f, 80.0f});
}

/** @brief Tests that an edge that leaves the image ends where it meets the border. */
TEST(Small_ImagingPolygon, ClipCutsAnEdgeAtItsCrossing)
{
    // Both slanted edges are half outside, so they meet x = 0 at y = 20 and y = 40.
    const Polygon left{Point{-20.0f, 10.0f}, Point{20.0f, 30.0f}, Point{-20.0f, 50.0f}};

    expect_polygon(clip_polygon(left, K_IMAGE), {0.0f, 20.0f, 20.0f, 30.0f, 0.0f, 40.0f});
}

/** @brief Tests that the clip finds an image corner that lies inside the polygon. */
TEST(Small_ImagingPolygon, ClipAddsTheImageCornerThePolygonContains)
{
    const Polygon clipped = clip_polygon(make_triangle_around_the_origin(), K_IMAGE);

    // The right edge meets x = 0 at y = 33 and y = 0 at x = 110 / 3.
    ASSERT_EQ(clipped.size(), 3u);
    EXPECT_EQ(clipped[0].x, 0.0f);
    EXPECT_EQ(clipped[0].y, 0.0f);
    EXPECT_FLOAT_EQ(clipped[1].x, 110.0f / 3.0f);
    EXPECT_EQ(clipped[1].y, 0.0f);
    EXPECT_EQ(clipped[2].x, 0.0f);
    EXPECT_FLOAT_EQ(clipped[2].y, 33.0f);
}

/** @brief Tests that a polygon around the whole image becomes the image's outline. */
TEST(Small_ImagingPolygon, ClipOfAPolygonAroundTheImageIsTheImage)
{
    const Polygon around{Point{-100.0f, -80.0f}, Point{200.0f, -80.0f}, Point{200.0f, 160.0f},
                         Point{-100.0f, 160.0f}};

    const Polygon clipped = clip_polygon(around, K_IMAGE);

    EXPECT_EQ(clipped.size(), 4u);
    EXPECT_EQ(area_of(clipped), 8000.0);
    expect_box(visible_polygon_box(around, K_IMAGE), 0.0f, 0.0f, 100.0f, 80.0f);
}

/** @brief Tests that the notch of a concave polygon stays open after the clip. */
TEST(Small_ImagingPolygon, ClipKeepsTheNotchOfAConcavePolygon)
{
    // A C of two arms, 10 high each, that leave the image on the left.
    const Polygon arms{Point{-10.0f, 0.0f},  Point{20.0f, 0.0f},  Point{20.0f, 30.0f},
                       Point{-10.0f, 30.0f}, Point{-10.0f, 20.0f}, Point{10.0f, 20.0f},
                       Point{10.0f, 10.0f},  Point{-10.0f, 10.0f}};

    expect_polygon(clip_polygon(arms, K_IMAGE),
                   {0.0f, 0.0f, 20.0f, 0.0f, 20.0f, 30.0f, 0.0f, 30.0f, 0.0f, 20.0f, 10.0f, 20.0f,
                    10.0f, 10.0f, 0.0f, 10.0f});
}

/** @brief Tests that a polygon of which fewer than three vertices remain comes back empty. */
TEST(Small_ImagingPolygon, ClipOfNothingVisibleIsEmpty)
{
    const Polygon outside{Point{-30.0f, 10.0f}, Point{-5.0f, 15.0f}, Point{-10.0f, 40.0f}};
    const Polygon segment{Point{10.0f, 10.0f}, Point{20.0f, 20.0f}};

    EXPECT_TRUE(clip_polygon(outside, K_IMAGE).empty());
    EXPECT_TRUE(clip_polygon(segment, K_IMAGE).empty());
    EXPECT_TRUE(clip_polygon(Polygon{}, K_IMAGE).empty());
}

/** @brief Tests that the clipped area is the integral of the polygon over the image. */
TEST_P(Small_ImagingPolygonClippedArea, EqualsTheIntegralOverTheImage)
{
    const Polygon clipped = clip_polygon(GetParam().polygon, K_IMAGE);

    expect_inside_the_image(clipped);
    EXPECT_NEAR(area_of(clipped), measure_visible_area(GetParam().polygon), K_AREA_TOLERANCE);
}

INSTANTIATE_TEST_SUITE_P(
    Convex, Small_ImagingPolygonClippedArea,
    ::testing::Values(
        ConvexCase{"AroundTheOrigin", make_triangle_around_the_origin()},
        ConvexCase{"AcrossTheLeftAndTheTop",
                   {Point{-20.0f, 30.0f}, Point{40.0f, -10.0f}, Point{60.0f, 50.0f}}},
        ConvexCase{"AcrossTheRightAndTheBottom",
                   {Point{90.0f, 70.0f}, Point{130.0f, 75.0f}, Point{95.0f, 120.0f}}},
        ConvexCase{"DiamondLargerThanTheHeight",
                   {Point{50.0f, -20.0f}, Point{120.0f, 40.0f}, Point{50.0f, 100.0f},
                    Point{-20.0f, 40.0f}}},
        ConvexCase{"Anticlockwise",
                   {Point{60.0f, 50.0f}, Point{40.0f, -10.0f}, Point{-20.0f, 30.0f}}}),
    [](const ::testing::TestParamInfo<ConvexCase>& info) { return info.param.name; });

/** @brief Tests that clip_outline clips every part and drops the one outside the image. */
TEST(Small_ImagingPolygon, ClipOutlineDropsThePartsItEmpties)
{
    const Outline outline{
        Polygon{Point{-50.0f, -50.0f}, Point{-40.0f, -50.0f}, Point{-40.0f, -40.0f}},
        Polygon{Point{-20.0f, 10.0f}, Point{20.0f, 30.0f}, Point{-20.0f, 50.0f}},
        Polygon{Point{60.0f, 50.0f}, Point{90.0f, 50.0f}, Point{90.0f, 70.0f}}};

    const Outline clipped = clip_outline(outline, K_IMAGE);

    ASSERT_EQ(clipped.size(), 2u);
    expect_polygon(clipped[0], {0.0f, 20.0f, 20.0f, 30.0f, 0.0f, 40.0f});
    expect_polygon(clipped[1], {60.0f, 50.0f, 90.0f, 50.0f, 90.0f, 70.0f});
    EXPECT_TRUE(clip_outline(Outline{}, K_IMAGE).empty());
}

/** @brief Tests that edges no longer than the limit are left whole. */
TEST(Small_ImagingPolygon, SubdivideLeavesShortEdgesWhole)
{
    expect_polygon(subdivide_polygon(make_square(), 4.0f),
                   {0.0f, 0.0f, 4.0f, 0.0f, 4.0f, 4.0f, 0.0f, 4.0f});
}

/** @brief Tests that each edge, the closing one included, gets the fewest pieces that fit. */
TEST(Small_ImagingPolygon, SubdivideSplitsEachEdgeByItsOwnLength)
{
    // Edges of 4, 3 and 5 at a limit of 2.5 take 2, 2 and 2 pieces.
    const Polygon triangle{Point{0.0f, 0.0f}, Point{4.0f, 0.0f}, Point{4.0f, 3.0f}};

    expect_polygon(subdivide_polygon(triangle, 2.5f),
                   {0.0f, 0.0f, 2.0f, 0.0f, 4.0f, 0.0f, 4.0f, 1.5f, 4.0f, 3.0f, 2.0f, 1.5f});
    expect_polygon(subdivide_polygon(triangle, 4.0f),
                   {0.0f, 0.0f, 4.0f, 0.0f, 4.0f, 3.0f, 2.0f, 1.5f});
}

/** @brief Tests that a polygon without an edge gains no vertex. */
TEST(Small_ImagingPolygon, SubdivideOfNoEdgeAddsNothing)
{
    EXPECT_TRUE(subdivide_polygon(Polygon{}, 1.0f).empty());
    expect_polygon(subdivide_polygon(Polygon{Point{3.0f, 5.0f}}, 1.0f), {3.0f, 5.0f});
}

/** @brief Tests that a limit that is zero, negative or not finite stops the process. */
TEST(Medium_ImagingPolygon, SubdivideRejectsALimitThatIsNotAboveZero)
{
    const float infinity = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    SA_EXPECT_FATAL(static_cast<void>(subdivide_polygon(make_square(), 0.0f)), "subdivide_polygon",
                    "longest edge of 0");
    SA_EXPECT_FATAL(static_cast<void>(subdivide_polygon(make_square(), -1.0f)),
                    "subdivide_polygon");
    SA_EXPECT_FATAL(static_cast<void>(subdivide_polygon(make_square(), infinity)),
                    "subdivide_polygon");
    SA_EXPECT_FATAL(static_cast<void>(subdivide_polygon(make_square(), nan)), "subdivide_polygon");
}

/** @brief Tests that map_polygon multiplies each axis by its scale, then adds its offset. */
TEST(Small_ImagingPolygon, MapScalesThenTranslatesEachAxis)
{
    Polygon polygon = make_square();

    map_polygon(polygon, 2.0f, 0.5f, 10.0f, -1.0f);

    expect_polygon(polygon, {10.0f, -1.0f, 18.0f, -1.0f, 18.0f, 1.0f, 10.0f, 1.0f});
}

/** @brief Tests that a polygon inside the image gives the bounds of its vertices. */
TEST(Small_ImagingPolygon, VisibleBoxOfAPolygonInsideTheImageIsItsBounds)
{
    const Polygon inside{Point{10.0f, 20.0f}, Point{50.0f, 25.0f}, Point{30.0f, 60.0f}};

    expect_box(visible_polygon_box(inside, K_IMAGE), 10.0f, 20.0f, 50.0f, 60.0f);
}

/** @brief Tests that a polygon wholly outside the image, and an empty one, give four zeros. */
TEST(Small_ImagingPolygon, VisibleBoxOfAPolygonOutsideTheImageIsZero)
{
    const Polygon above_left{Point{-30.0f, -20.0f}, Point{-5.0f, -25.0f}, Point{-10.0f, -3.0f}};
    const Polygon right{Point{120.0f, 10.0f}, Point{180.0f, 40.0f}, Point{130.0f, 90.0f}};

    expect_box(visible_polygon_box(above_left, K_IMAGE), 0.0f, 0.0f, 0.0f, 0.0f);
    expect_box(visible_polygon_box(right, K_IMAGE), 0.0f, 0.0f, 0.0f, 0.0f);
    expect_box(visible_polygon_box(Polygon{}, K_IMAGE), 0.0f, 0.0f, 0.0f, 0.0f);
}

/** @brief Tests that edges crossing the image's lines bound the visible part. */
TEST(Small_ImagingPolygon, VisibleBoxUsesTheCrossingsOfTheImageLines)
{
    const Polygon crossing{Point{-20.0f, 30.0f}, Point{40.0f, -10.0f}, Point{60.0f, 50.0f}};
    const Polygon slant{Point{90.0f, 70.0f}, Point{130.0f, 75.0f}, Point{95.0f, 120.0f}};

    expect_box(visible_polygon_box(crossing, K_IMAGE), 0.0f, 0.0f, 60.0f, 50.0f);
    expect_box(visible_polygon_box(slant, K_IMAGE), 90.0f, 70.0f, 100.0f, 80.0f);
}

/** @brief Tests that an image corner inside the polygon belongs to the visible part. */
TEST(Small_ImagingPolygon, VisibleBoxIncludesTheImageCornerThePolygonContains)
{
    const PixelBox box = visible_polygon_box(make_triangle_around_the_origin(), K_IMAGE);

    EXPECT_EQ(box.x1, 0.0f);
    EXPECT_EQ(box.y1, 0.0f);
    EXPECT_FLOAT_EQ(box.x2, 110.0f / 3.0f);
    EXPECT_FLOAT_EQ(box.y2, 33.0f);
}

/** @brief Tests that the visible box of an outline is the union of the boxes of its parts. */
TEST(Small_ImagingPolygon, VisibleBoxOfAnOutlineIsTheUnionOfItsParts)
{
    const Outline outline{Polygon{Point{10.0f, 10.0f}, Point{20.0f, 10.0f}, Point{20.0f, 20.0f}},
                          Polygon{Point{60.0f, 50.0f}, Point{90.0f, 50.0f}, Point{90.0f, 70.0f}}};

    expect_box(visible_outline_box(outline, K_IMAGE), 10.0f, 10.0f, 90.0f, 70.0f);
}

/** @brief Tests that a part outside the image adds nothing to the visible box of an outline. */
TEST(Small_ImagingPolygon, VisibleBoxOfAnOutlineIgnoresAPartOutsideTheImage)
{
    const Outline outline{Polygon{Point{10.0f, 10.0f}, Point{20.0f, 10.0f}, Point{20.0f, 20.0f}},
                          Polygon{Point{-50.0f, -50.0f}, Point{-40.0f, -50.0f},
                                  Point{-40.0f, -40.0f}}};

    expect_box(visible_outline_box(outline, K_IMAGE), 10.0f, 10.0f, 20.0f, 20.0f);
    expect_box(visible_outline_box(Outline{}, K_IMAGE), 0.0f, 0.0f, 0.0f, 0.0f);
}

/** @brief Tests that map_outline moves every part. */
TEST(Small_ImagingPolygon, MapOutlineMovesEveryPart)
{
    Outline outline{Polygon{Point{1.0f, 2.0f}}, Polygon{Point{3.0f, 4.0f}}};

    map_outline(outline, 2.0f, 3.0f, 1.0f, -1.0f);

    expect_polygon(outline[0], {3.0f, 5.0f});
    expect_polygon(outline[1], {7.0f, 11.0f});
}
