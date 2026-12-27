# modules/vision/detect/include/SushiAI/vision/detect/level_rows.hpp

## LevelPlacement, join_level, split_level

An assigner works over all anchors at once and a head's graph works level by level. The two meet in
an array `[B, A, C]` whose anchor axis holds the levels end to end. `LevelPlacement` says where one
level sits in it: the extents of the joined array, the level's first anchor and its anchor count.

A level's `[B, H, W, C]` output is row-major with its channels innermost, so its cells are already
in anchor order and an image's rows of a level are one run of values. `join_level` copies those
runs into the joined array and `split_level` copies them out; neither touches another level's rows.

`InvalidDescription` comes back for a negative extent, a level that does not fit in the anchors and
an array that does not hold the values the placement gives.
