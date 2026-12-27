# modules/vision/detect/include/SushiAI/vision/detect/box_format.hpp

## xyxy_to_xywh, xywh_to_xyxy

A box is four values. As corners they are `x1 y1 x2 y2`; as centre and size they are the midpoint
of the two corners of each axis and the distance between them. The two functions convert `[N, 4]`
arrays one into the other and may write over their input. An array that does not hold whole boxes,
or an output of another size, stops the process.

`K_BOX_VALUES` is 4, the width of a box row in either form.
