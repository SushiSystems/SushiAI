# tests/vision/training/test_free_host_assignment.cpp


Suites: `Small_FreeHostAssignment`.

Tests `FreeHostAssignment` over the two-level objective of `free_objective_ports.hpp`. No case
needs a device.

### ListsBoxesThenScoresOfEachLevel

Four ports, boxes then scores of each level: 256, 64, 64 and 16 values.

### CheckRefusesANonFiniteBox

A NaN in the box of the second image is refused, naming truth slot 1.

### AssignRefusesAnotherPortCount

An empty port list is refused, naming the 4 ports it reads.

### WritesTheProjectionLeafAtItsSizeOnly

The projection leaf holds 0 and 1; a span of three values is refused.
