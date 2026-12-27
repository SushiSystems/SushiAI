# tests/vision/imaging/test_polygon.cpp

Suites: `Small_ImagingPolygon`, `Small_ImagingPolygonClippedArea` and `Medium_ImagingPolygon`.

Tests the moves, the clip, the subdivision and the visible box of a polygon.

This file needs no device. `Small_ImagingPolygon` covers
`modules/vision/imaging/include/SushiAI/vision/imaging/polygon.hpp`. Every expected vertex and box is
worked by hand; the area of a clipped polygon is held against an integral that clips nothing.

## K_IMAGE

80 rows by 100 columns.

## expect_polygon and expect_box

`expect_polygon` compares a polygon with a flat list of expected x, y values, and `expect_box` the four
edges of a `PixelBox`, both exactly.

## make_square and make_triangle_around_the_origin

`make_square` returns the square from (0, 0) to (4, 4). `make_triangle_around_the_origin` returns
(-40, -40), (70, -30), (-30, 60), which contains the image's origin.

## area_of and measure_visible_area

`area_of` is the shoelace formula. `measure_visible_area` sums the width of a convex polygon inside
`K_IMAGE` on `K_LINES_PER_PIXEL`, 1024, lines per row. The width of a convex region rises and then
falls along y, so its total variation is at most 200 pixels, and the midpoint rule errs by at most
200 / 1024 square pixels, which is `K_AREA_TOLERANCE`.

## expect_inside_the_image

Checks each vertex against `[0, 100]` by `[0, 80]`.

## ConvexCase and Small_ImagingPolygonClippedArea

`ConvexCase` names one convex polygon; `Small_ImagingPolygonClippedArea` is the parameterised suite
over five of them.

## ClipLeavesAPolygonInsideTheImageAlone

A triangle inside `K_IMAGE` comes back with its three vertices in order.

## ClipCountsTheBorderAsInside

The image's own outline comes back unchanged.

## ClipCutsAnEdgeAtItsCrossing

A triangle whose left half is outside ends at (0, 20) and (0, 40), the midpoints of its two slanted
edges.

## ClipAddsTheImageCornerThePolygonContains

The triangle around the origin becomes (0, 0), (110 / 3, 0), (0, 33). Its right edge runs from
(70, -30) to (-30, 60), and a third of 110 and 33 are where that line meets the two axes.

## ClipOfAPolygonAroundTheImageIsTheImage

A rectangle around the image gives four vertices, an area of 8000 and the image as visible box.

## ClipKeepsTheNotchOfAConcavePolygon

A C whose two arms leave the image on the left keeps its eight vertices, with x = -10 moved to the
crossing at x = 0.

## ClipOfNothingVisibleIsEmpty

A triangle left of the image, a segment of two vertices inside it and an empty polygon all give no
vertex.

## EqualsTheIntegralOverTheImage

For each `ConvexCase` the clip has no vertex outside the image, and its area is `measure_visible_area`
within `K_AREA_TOLERANCE`.

## ClipOutlineDropsThePartsItEmpties

Of three parts, the one outside goes, the one across the border is cut and the one inside stays. An
outline of no part stays empty.

## SubdivideLeavesShortEdgesWhole

The square of side 4 at a limit of 4 keeps its four vertices.

## SubdivideSplitsEachEdgeByItsOwnLength

The triangle with edges of 4, 3 and 5 gains the midpoint of each edge at a limit of 2.5. At a limit of
4 only the closing edge, of length 5, gains one.

## SubdivideOfNoEdgeAddsNothing

An empty polygon stays empty and a polygon of one vertex keeps it.

## SubdivideRejectsALimitThatIsNotAboveZero

Suite `Medium_ImagingPolygon`, because a death test starts a child process. Limits of 0, -1, infinity
and NaN stop the process with "subdivide_polygon".

## MapScalesThenTranslatesEachAxis

`map_polygon` with scales 2 and 0.5 and offsets 10 and -1 maps the square to the corners
(10, -1), (18, -1), (18, 1), (10, 1).

## VisibleBoxOfAPolygonInsideTheImageIsItsBounds

A triangle inside `K_IMAGE` has the visible box (10, 20, 50, 60).

## VisibleBoxOfAPolygonOutsideTheImageIsZero

A triangle above and left of the image, one to its right and an empty polygon each give four
zeros.

## VisibleBoxUsesTheCrossingsOfTheImageLines

A triangle crossing the top and left edges gives (0, 0, 60, 50), and one crossing the right
and bottom edges gives (90, 70, 100, 80).

## VisibleBoxIncludesTheImageCornerThePolygonContains

The triangle around the origin has the visible box (0, 0, 110 / 3, 33).

## VisibleBoxOfAnOutlineIsTheUnionOfItsParts

Two triangles with bounds (10, 10, 20, 20) and (60, 50, 90, 70) in `K_IMAGE` give (10, 10, 90, 70).

## VisibleBoxOfAnOutlineIgnoresAPartOutsideTheImage

A triangle inside the image and one wholly above and left of it give the box of the first, and an
outline of no part gives four zeros.

## MapOutlineMovesEveryPart

`map_outline` with scales 2 and 3 and offsets 1 and -1 moves (1, 2) to (3, 5) and (3, 4) to (7, 11).
