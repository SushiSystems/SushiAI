# tests/applications/programs/source/test_weights_import/test_decoder_reference.cpp

Suites: `Medium_DecoderReference`, in a build that links the language domain.

The torch side is `tools/reference/export_decoder_reference.py`: torch's embeddings and its
pre-norm `TransformerEncoder` of two blocks, with a head tied to the token table. It writes the
files of `fixtures/decoder_reference/`, whose `MANIFEST.json` records the torch version, the seed
and each file's hash. Each case imports them through `import_weights_file` under the name map the
exporter writes, then loads the written file as `sushiai inference` does. The float32 bound is
1024 unit roundoffs.

## OneImportedBlockGivesTheValuesOfTorch

The three rows embedding, position embedding and one block, with the second block and the last
norm dropped by the map, give torch's first encoder layer on a window of eight ids.

## TheWindowGeneratorGivesTheTokensOfTorch

The window generator continues the prompt `1, 2, 3` by twelve greedy tokens, past the window of
eight, and gives torch's tokens. The exporter keeps a seed only when every choice leads by more
than 0.02 logits.

## TheCachedGeneratorGivesTheTokensOfTorch

The one-position step with the key and value cache gives the same twelve tokens.

## OneUpdateGivesTheLossAndTheWeightsOfTorch

One SGD step at a rate of 0.5, a weight decay of 0.1 on the linear weights and a global-norm clip
of 0.5, over a batch of two windows, gives torch's loss, and every parameter equals the one torch
wrote after the same step.
