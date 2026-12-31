# tests/vision/training/test_free_device_assignment.cpp

Suites: `Small_FreeDeviceAssignment`, `Medium_FreeDeviceAssignment`,
`Small_FreeDeviceAssignmentRuns`.

Tests `FreeDeviceAssignment`, whose kernels assign the truth of an anchor-free step where the ports
are. The reference is `FreeHostAssignment`, tested by itself on hand-written ports in
`test_free_assignment_stage.cpp`. Both read the same drawn ports of three levels over a 64 by 64
input. The truth puts six boxes in the first image, none in the second and three in the third.
Their centres lie within 24 pixels of the middle, so the boxes contest anchors.

Rows: a head with 4 bins a side; the same head with a one-to-one copy, which ranks its candidates
twice; a head of plain distances with an L1 term; and a head whose images carry weights.

### FillsTheLeavesOfTheHostStage

Every leaf the loss reads is compared, among them the box mask, which is 0 or 1 and so shows an
anchor given to another box. The bound is 2048 float unit roundoffs of the largest value of the
leaf, the bound the test of the host stage uses for a value behind a softmax and a complete IoU. A
leaf the reference leaves at zero must be exactly zero; a kind of leaf that is zero on every level of
the reference fails the case, since the one-to-one copy gives a box one anchor and so leaves some
levels empty. The `Small_` suite runs the kernels as host loops, the `Medium_` suite on the device.

### ALargerTruthIsAssignedAfterASmallerOne

A recording has slots for 64 boxes an image. A truth of 70 follows one of 6, so the kernels are
recorded again.

### AValueThatIsNotFiniteIsNamed

A NaN at score 5 of level 1 is refused with its level and index. The same port made finite again is
assigned, so the refusal does not outlast its batch.

### BindRefusesAnotherPortCount

No port is refused, naming the 6 the assignment reads.
