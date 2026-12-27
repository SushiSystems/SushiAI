# modules/vision/imaging/include/SushiAI/vision/imaging/polygon.hpp


## Point, Polygon and Outline

A `Polygon` is a list of vertices in order; the last joins the first. An `Outline` is the polygons of
one object, one per part, so an object cut in two by something in front of it holds two. An object
without a polygon has an outline of no part. The unit of a coordinate, a fraction of the image or a
pixel, is the owner's to state.

## map_polygon and map_outline

`x` becomes `x * scale_x + offset_x` and `y` becomes `y * scale_y + offset_y`, in `float`, the
product first. A box edge moved with the same numbers lands on the same value.

## clip_polygon and clip_outline

`clip_polygon(polygon, size)` cuts a polygon with the four half planes `x >= 0`, `x <= w`, `y >= 0`
and `y <= h`, in that order (Sutherland and Hodgman, 1974, "Reentrant polygon clipping"). For each
edge from `a` to `b`, the closing edge first, it emits

1. the point where the edge meets the line, when exactly one end is inside;
2. `b`, when `b` is inside.

A point on the line is inside. The crossing is computed in `double` and held between the two ends of
its edge, and its coordinate on the line is the line's own value, so no vertex of the result lies
outside the image. A polygon wholly inside comes back vertex for vertex.

A result of fewer than three vertices comes back empty. A vertex that lies on
the border beside one outside is emitted twice, once as the crossing. A concave polygon that the
border cuts into pieces stays one polygon whose pieces are joined along the border.

`clip_outline` clips every part and drops the empty ones.

## subdivide_polygon

`subdivide_polygon(polygon, longest_edge)` splits an edge of length `d` into `ceil(d / longest_edge)`
equal pieces, the closing edge included. `ElasticTransform` calls it before it moves the vertices: a
displacement field bends an edge between two of them, and only a vertex can follow the bend. A
straight-line warp needs no split. A `longest_edge` that is not finite or not above zero stops the
process.

## visible_polygon_box and visible_outline_box

The bounds of what `clip_polygon` or `clip_outline` leaves, and four zeros when nothing is left.
