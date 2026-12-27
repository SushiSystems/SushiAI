# modules/vision/imaging/include/SushiAI/vision/imaging/labels.hpp


## parse_label_text

One object per line, in the layout of a Darknet label file. Fields are separated by spaces or tabs and
lines end with `\n`, `\r\n` or `\r`. A line without a field is skipped but counted, and a text without
rows is a background image: an empty set.

The field count of a row decides its kind, so one text may hold both kinds:

| Fields | Row |
| --- | --- |
| 5 | `class x_center y_center width height`, fractions of the image |
| 7 or more, odd | `class x1 y1 x2 y2 x3 y3 ...`, the vertices of a polygon |

A polygon row keeps its vertices and gives the box around them.

## Checks

| What | Accepted |
| --- | --- |
| Field count | 5, or an odd count from 7 on |
| Every field | One whole decimal number, a leading `+` allowed, whose magnitude a `float` holds. A nonzero value below the least normal `double` is refused, so every standard library gives the same answer |
| Class | A whole number in `[0, class_count)` |
| `x_center`, `y_center`, each coordinate of a vertex | `[-0.01, 1.01]`, `K_LABEL_COORDINATE_SLACK` around the image |
| `width`, `height` | `[0, 1.01]`. Zero passes; the dataset audit reports it |

A tool that writes the index of the last pixel as an edge is one pixel off, which is at most 0.01 of a
side of 100 pixels or more. A value inside the tolerance is stored as it is. The bounds are compared in
`float`, the type the value is stored in, so `1.01` itself passes.

The box around a polygon has no check of its own. Two vertices at -0.01 and 1.01 give a width of 1.02,
and the row is accepted.

A row equal to an earlier one in class and in every value is dropped, and the first keeps its place.
Values are compared, so `5.0 .5` repeats `5 0.5`.

## Failures

| Code | When |
| --- | --- |
| `InvalidFile` | A row fails a check; the message is `parse_label_text: line N: ` and the cause, with the field |
| `OutOfMemory` | An allocation fails |

Line numbers start at 1. The caller adds the name of the file.
