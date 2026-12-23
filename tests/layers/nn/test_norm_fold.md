# tests/layers/nn/test_norm_fold.cpp

Suites are named in the source file. The cases pin three promises of `norm_fold.hpp`:

- a convolution that has its own bias, a standardised weight or an adapter does not fold;
- applying a fold scales the filters by the normalisation and writes the offset;
- a trace that was given no `NormFoldList` folds nothing, so training is unaffected.
