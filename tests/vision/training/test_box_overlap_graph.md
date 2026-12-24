# tests/vision/training/test_box_overlap_graph.cpp


Suites: `Medium_BoxOverlapGraph`.

Runs `split_box_corners` and `emit_box_overlap` on the engine over corner boxes.

### MatchesIouWorkedByHand

With epsilon 0, two 2 by 2 boxes shifted by one give 1/7, equal boxes give 1 and disjoint boxes 0.

### AddsEpsilonToTheHeightsAndTheUnion

With epsilon 1 and two equal 2 by 2 boxes, the height reads 3 and the IoU 4/9: areas 6 and 6, an
intersection of 4, a union of 8 plus 1.
