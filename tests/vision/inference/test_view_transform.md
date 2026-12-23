# tests/vision/inference/test_view_transform.cpp

Suites: `Small_ViewTransform`.

Tests the host transforms of `view_transform.hpp`.

### MirrorsTheColumnsOfEachImage

Two images of one row, three columns and two channels keep their channel order and reverse their
columns.

### RefusesValuesThatAreNotItsImages

Five values are not one 2 by 3 image.

### RestoresRowsToTheImage

A box of a 32 by 64 view goes to a 16 by 32 image, plain and mirrored, against hand values.

### RestoresTheMapOfAMirroredView

A two-column map of a mirrored view comes back reversed.
