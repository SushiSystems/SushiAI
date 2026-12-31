# tests/core/graph/test_norm_folding.cpp

Suites: `Small_NormFolding` and `Small_NormFoldingKept`, with one row per extra reader.

The file covers `Graph::fold_batch_norms`. Every case uses one convolution of one tap over a
[1, 1, 1, 1] image and the evaluation normalisation behind it, so each expected number is worked
out by hand. No device is needed: the numeric case runs on `HostEvaluator`.

## APairBecomesAConvolutionWithTheShiftAsItsBias

The rewritten graph holds no `K_CHANNEL_AFFINE` and no `K_BATCHNORM_FOLD`. The normalised value
keeps its id, its producer is the reshape, and that reshape reads a `K_BIAS_ADD` over beta.

## EveryRewrittenNodeStandsAfterTheValuesItReads

A leaf is a node, and a normalisation layer declares beta after the convolution layer has traced
its product. The bias must therefore be added at the normalisation's place. The case counts the
reads that come before their producer; `insert_casts` stops the process on the first of them.

## AFoldNamesTheStateOfItsPair

`NN::apply_norm_folds` finds each tensor by its `StateID`, so the five identities and the epsilon
of the returned fold are compared with the ones the leaves were bound to.

## TheRewrittenGraphGivesTheNormalisedValue

The filter 2, gamma 4, beta 1, mean 0.5, variance 3 and epsilon 1 turn the image 3 into 12. The
case writes the folded filter 4 and the folded bias 0 by hand and expects the same 12, exactly,
since every intermediate is a small binary fraction.

## APairWithAnotherReaderStays

Rows: the unnormalised image, the filter and beta. Folding changes what each of them holds, so a
second reader of any of the three keeps the pair as it was traced.

## AnObservedConvolutionStays

A model may publish the convolution's own result. The caller names it in `observed`, and the pass
leaves the pair alone.
