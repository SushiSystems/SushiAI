# tests/layers/train/test_layer_decay_assigner.cpp


Suites: `Small_BlockIndex`, `Small_LayerDecayAssigner`, `Small_LayerDecayOptions`,
`Small_LayerDecaySection`, `Small_LayerDecaySectionRefusal`.

Tests `LayerDecayAssigner`, `block_index_of`, `check_layer_decay_options` and
`make_layer_decay_assigner` of `layer_decay_assigner.hpp`. The model of the file has an embedding
`embed.table`, the blocks `layers.0` and `layers.1`, and `head.weight`, so L is 2. Every decay is
0.5, whose powers float64 holds exactly, so the scales are compared with `EXPECT_EQ`. This file
needs no device.

## half_decay, assign_model, scales_of, IndexRow, RefusedRow

`half_decay` returns options of the decay 0.5 and `assign_model` sorts the model with an assigner
over the options it is given. `scales_of` reads the `lr_scale` of each group. An `IndexRow` holds a parameter name and the block index it states; a
`RefusedRow` holds an object the factory refuses and the two things its message must name.

## TheIndexFollowsThePrefix

Suite `Small_BlockIndex`, eight rows over the prefix `layers.`. `layers.3.weight` states 3,
`layers.12.attention.query.weight` states 12 and `layers.7` states 7. Another prefix, no digit
after the prefix, a letter after the digits, the prefix alone and an index of ten digits state no
block.

## ABlockTakesTheDecayOfItsDepth

The assignment holds four groups. Block 0 has the scale 0.25, block 1 the scale 0.5 and the last
group the scale 1.

## AParameterIsInTheGroupOfItsBlock

The indices are 3, 1, 2, 2, 3: the embedding and the head are in the last group, and the bias of a
block is in the group of its block.

## TheStemTakesOneMoreDecayThanTheFirstBlock

With the stem pattern `embed.*`, the embedding is in group 0, whose scale is 0.125.

## AStatedCountOfBlocksSetsTheDepth

With `layers` 4 the assignment holds six groups, block 0 has the scale 0.0625 and the head is in
group 5.

## ADecayOfOneLeavesEveryRate

Default options, whose decay is 1, give each of the four groups the scale 1.

## AnotherPrefixReadsItsOwnBlocks

With the prefix `encoder.blocks.`, `encoder.blocks.0.weight` is in group 1 and `layers.5.weight`,
which does not carry the prefix, in the last group.

## AModelWithoutABlockIsRefused

With the prefix `blocks.`, which no name carries, the assignment returns `InvalidDescription`
naming "no block" and `'blocks.'`.

## ABlockPastTheStatedCountIsRefused

With `layers` 1 and a name in block 1, the assignment returns `InvalidDescription` naming "block 1"
and "1 block(s)".

## AStemPatternNoNameMatchesIsRefused

The stem pattern `patch_embed.*` returns `InvalidDescription` naming the stem and the pattern.

## ADecayOutsideTheUnitIntervalIsRefused

`check_layer_decay_options` refuses the decays 0, 1.5 and NaN with `InvalidDescription`.

## AnEmptyPrefixOrStemPatternIsRefused

`check_layer_decay_options` refuses an empty prefix and an empty stem pattern.

## AnObjectIsReadIntoItsOptions

`{"type": "llrd", "decay": 0.5, "prefix": "layers.", "layers": 4, "stem": ["embed.*"]}` sorts the
model into 0, 1, 2, 2, 5, and the stem group has the scale 0.03125.

## TheDecayAloneReadsTheDefaultPrefix

`{"type": "llrd", "decay": 0.5}` sorts the model into 3, 1, 2, 2, 3.

## TheObjectIsRefused

Suite `Small_LayerDecaySectionRefusal`, ten rows, each `InvalidDescription`: a value that is no
object, no `decay`, a `decay` that is no number, a `decay` of 2, a `prefix` that is no string,
`layers` 0, a `stem` that is no array, a stem entry that is no string, an empty stem entry and an
unknown key.
