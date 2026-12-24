# tests/vision/training/test_yolox_host_assignment.cpp


Suites: `Small_YoloxHostAssignment`.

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
