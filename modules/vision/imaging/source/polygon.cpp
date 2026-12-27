/**************************************************************************/
/* polygon.cpp                                                            */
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
 * @file polygon.cpp
 * @brief Implements the moves, the clip, the subdivision and the visible box of an outline.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/polygon.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <SushiAI/failure/check.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds the fewest vertices that enclose an area. */
        constexpr std::size_t K_MIN_VERTICES = 3;

        /** @brief Names one coordinate of a point. */
        using Coordinate = float Point::*;

        /** @brief Holds the points on one side of a line parallel to an axis, the line included. */
        struct HalfPlane
        {
            Coordinate normal;  /**< The coordinate the line fixes. */
            Coordinate tangent; /**< The coordinate that runs along the line. */
            float line;         /**< The value of normal on the line. */
            bool is_lower_kept; /**< Whether the values below the line are inside. */

            /** @brief Reports whether a point lies on the kept side or on the line. */
            [[nodiscard]] bool contains(const Point& point) const noexcept
            {
                return is_lower_kept ? point.*normal <= line : point.*normal >= line;
            }

            /**
             * @brief Returns the point where the segment from @p a to @p b meets the line.
             * @pre One end is inside and the other is not.
             */
            [[nodiscard]] Point crossing(const Point& a, const Point& b) const noexcept
            {
                const double start = a.*normal;
                const double share = (line - start) / (static_cast<double>(b.*normal) - start);
                const double from = a.*tangent;
                const double to = b.*tangent;
                const double met = from + share * (to - from);

                // Rounding must not carry the point past either end, or it could leave the image.
                const double held = std::clamp(met, std::min(from, to), std::max(from, to));

                Point point;
                point.*normal = line;
                point.*tangent = static_cast<float>(held);
                return point;
            }
        };

        /** @brief Returns the part of a closed polygon inside one half plane. */
        [[nodiscard]] Polygon cut(const Polygon& polygon, const HalfPlane& plane)
        {
            Polygon kept;
            if (polygon.empty())
                return kept;

            // Starting at the closing edge makes the first vertex the first one emitted.
            kept.reserve(polygon.size() + 1);
            Point a = polygon.back();
            bool is_a_inside = plane.contains(a);

            for (const Point& b : polygon)
            {
                const bool is_b_inside = plane.contains(b);
                if (is_a_inside != is_b_inside)
                    kept.push_back(plane.crossing(a, b));
                if (is_b_inside)
                    kept.push_back(b);

                a = b;
                is_a_inside = is_b_inside;
            }

            return kept;
        }

        /** @brief Widens @p box to every vertex; a box without a vertex yet takes the first one. */
        void widen(PixelBox& box, bool& has_vertex, const Polygon& polygon) noexcept
        {
            for (const Point& point : polygon)
            {
                if (!has_vertex)
                    box = PixelBox{point.x, point.y, point.x, point.y};

                has_vertex = true;
                box.x1 = std::min(box.x1, point.x);
                box.y1 = std::min(box.y1, point.y);
                box.x2 = std::max(box.x2, point.x);
                box.y2 = std::max(box.y2, point.y);
            }
        }
    } // namespace

    void map_polygon(Polygon& polygon, float scale_x, float scale_y, float offset_x,
                     float offset_y) noexcept
    {
        for (Point& point : polygon)
            point = Point{point.x * scale_x + offset_x, point.y * scale_y + offset_y};
    }

    void map_outline(Outline& outline, float scale_x, float scale_y, float offset_x,
                     float offset_y) noexcept
    {
        for (Polygon& part : outline)
            map_polygon(part, scale_x, scale_y, offset_x, offset_y);
    }

    Polygon clip_polygon(const Polygon& polygon, ImageSize size) noexcept
    {
        const std::array<HalfPlane, 4> image = {
            HalfPlane{&Point::x, &Point::y, 0.0f, false},
            HalfPlane{&Point::x, &Point::y, static_cast<float>(size.width), true},
            HalfPlane{&Point::y, &Point::x, 0.0f, false},
            HalfPlane{&Point::y, &Point::x, static_cast<float>(size.height), true}};

        Polygon visible = polygon;
        for (const HalfPlane& plane : image)
            visible = cut(visible, plane);

        if (visible.size() < K_MIN_VERTICES)
            visible.clear();

        return visible;
    }

    Outline clip_outline(const Outline& outline, ImageSize size) noexcept
    {
        Outline visible;
        visible.reserve(outline.size());

        for (const Polygon& part : outline)
        {
            Polygon clipped = clip_polygon(part, size);
            if (!clipped.empty())
                visible.push_back(std::move(clipped));
        }

        return visible;
    }

    Polygon subdivide_polygon(const Polygon& polygon, float longest_edge) noexcept
    {
        SA_FATAL_IF(!(longest_edge > 0.0f) || !std::isfinite(longest_edge),
                    "subdivide_polygon: a longest edge of {} must be finite and above zero",
                    longest_edge);

        Polygon divided;
        divided.reserve(polygon.size());

        for (std::size_t i = 0; i < polygon.size(); ++i)
        {
            const Point& start = polygon[i];
            const Point& end = polygon[(i + 1) % polygon.size()];
            const double across = static_cast<double>(end.x) - start.x;
            const double down = static_cast<double>(end.y) - start.y;
            const double pieces =
                std::ceil(std::hypot(across, down) / static_cast<double>(longest_edge));

            divided.push_back(start);
            for (std::int64_t piece = 1; static_cast<double>(piece) < pieces; ++piece)
            {
                const double share = static_cast<double>(piece) / pieces;
                divided.push_back(Point{static_cast<float>(start.x + share * across),
                                        static_cast<float>(start.y + share * down)});
            }
        }

        return divided;
    }

    PixelBox visible_polygon_box(const Polygon& polygon, ImageSize size) noexcept
    {
        PixelBox box;
        bool has_vertex = false;
        widen(box, has_vertex, clip_polygon(polygon, size));
        return box;
    }

    PixelBox visible_outline_box(const Outline& outline, ImageSize size) noexcept
    {
        PixelBox box;
        bool has_vertex = false;
        for (const Polygon& part : outline)
            widen(box, has_vertex, clip_polygon(part, size));

        return box;
    }
} // namespace SushiAI::Vision::Imaging
