# tests/vision/training/test_yolox_host_assignment.cpp


Suites: `Small_YoloxHostAssignment`, `Medium_YoloxHostAssignmentReference`.

Tests `YoloxHostAssignment` over `yolox_one_level_case.hpp`. One truth of class 0 has the corners
`[8, 0, 16, 8]`, and the box logits of cell 1 decode to exactly that box. No case needs a device.

### ListsThePortsOfEachLevel

The ports are the class, box and objectness outputs of level 0, and there are 12 leaves.

### MatchesTheCellThatPredictsTheTruth

Cell 1 alone is matched. Its box target is `[1, 0, 2, 1]` in cells and the foreground count is 1.

### TheL1SwitchFollowsSetL1

The switch leaf is 0 until `set_l1(true)`.

### RefusesANonFiniteOutput

A NaN objectness is refused, naming `level0.objectness`.

### RefusesALabelPastTheClasses

`check` refuses a label 1 for a model of one class.

The `Medium_` cases assign the head outputs and the truth of `yolox_loss/loss.sacp`, which
`tools/reference/export_yolox_loss_reference.py` writes from YOLOX 0.3.0: three images, levels of
8, 4 and 2 cells, three classes, four boxes and one image without any. `yolox_reference_case.hpp`
reads the dump for them and for `test_yolox_objective.cpp`. They skip when the file is
absent.

### MatchesTheCellsTheReferenceMatches

On every level SimOTA matches the cells YOLOX matches, and no other.

### FillsTheTargetsTheReferenceComputes

On the matched cells the box targets in cells and the class targets, one-hot times the IoU, equal
YOLOX's to 256 float32 unit roundoffs.
