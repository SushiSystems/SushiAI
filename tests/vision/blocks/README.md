# tests/vision/blocks

The tests of the module `vision/blocks`, one file per header of `modules/vision/blocks/include/`. The suite prefix of a case gives its ctest label.

Where a case compares numbers, it traces the block in evaluation mode and runs the graph on
`Graph::HostEvaluator` over the state that `host_state_support.hpp` writes (`write_state_by`, a rule
per state name), so no engine starts.

## Test files

Each test file has a page beside it that says what its cases pin.

| Test file | Page |
| --- | --- |
| `test_attention.cpp` | [`test_attention.md`](test_attention.md) |
| `test_bottleneck.cpp` | [`test_bottleneck.md`](test_bottleneck.md) |
| `test_c2psa.cpp` | [`test_c2psa.md`](test_c2psa.md) |
| `test_c2f.cpp` | [`test_c2f.md`](test_c2f.md) |
| `test_c3.cpp` | [`test_c3.md`](test_c3.md) |
| `test_c3k.cpp` | [`test_c3k.md`](test_c3k.md) |
| `test_c3k2.cpp` | [`test_c3k2.md`](test_c3k2.md) |
| `test_conv_norm.cpp` | [`test_conv_norm.md`](test_conv_norm.md) |
| `test_decoupled_head.cpp` | [`test_decoupled_head.md`](test_decoupled_head.md) |
| `test_detect_head.cpp` | [`test_detect_head.md`](test_detect_head.md) |
| `test_focus.cpp` | [`test_focus.md`](test_focus.md) |
| `test_psa_block.cpp` | [`test_psa_block.md`](test_psa_block.md) |
| `test_segment_head.cpp` | [`test_segment_head.md`](test_segment_head.md) |
| `test_sppf.cpp` | [`test_sppf.md`](test_sppf.md) |
| `test_convnext_block.cpp` | [`test_convnext_block.md`](test_convnext_block.md) |
| `test_global_response_norm.cpp` | [`test_global_response_norm.md`](test_global_response_norm.md) |
| `test_patch_embed.cpp` | [`test_patch_embed.md`](test_patch_embed.md) |
| `test_rotary_embedding_2d.cpp` | [`test_rotary_embedding_2d.md`](test_rotary_embedding_2d.md) |
| `test_squeeze_excite.cpp` | [`test_squeeze_excite.md`](test_squeeze_excite.md) |
| `test_token_attention.cpp` | [`test_token_attention.md`](test_token_attention.md) |
| `test_token_feed_forward.cpp` | [`test_token_feed_forward.md`](test_token_feed_forward.md) |
| `test_token_norm.cpp` | [`test_token_norm.md`](test_token_norm.md) |
| `test_token_pool.cpp` | [`test_token_pool.md`](test_token_pool.md) |
| `test_vit_block.cpp` | [`test_vit_block.md`](test_vit_block.md) |
