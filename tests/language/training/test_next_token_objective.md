# tests/language/training/test_next_token_objective.cpp


Suites: `Small_LanguageTrainingNextTokenObjective`, `Small_LanguageTrainingNextTokenObjectiveExtents`,
`Small_LanguageTrainingNextTokenObjectiveSizes`,
`Small_LanguageTrainingNextTokenObjectiveFactory`, `Small_LanguageTrainingNextTokenObjectiveOutputKey`,
`Medium_NextTokenObjective`, `Medium_NextTokenTrainer`, `Medium_DecoderOverfit`,
`Large_DecoderOverfit`.

Tests `Language::Training::NextTokenObjective` in
`modules/language/training/include/SushiAI/language/training/next_token_objective.hpp` and its factory `make_next_token_objective`. Unless a
case says otherwise the batch has two rows of three positions over a vocabulary of five, and the
factory's context publishes one output "out" of the shape [2, 3, 5]. The small suites build
graphs and read descriptions on the host and use no device. The medium suites run on the engine.

## MakeRefusesAnExtentBelowOne

`make` fails with `InvalidDescription` and "at least 1" for a batch of 0, a length of 0 and a
vocabulary of 0, naming all three extents ("got 0, 3 and 5" and so on). The three are rows. The
getters of a made objective are not asserted.

## MakeAcceptsAnyBatchLengthAndVocabulary

`make(32, 256, 8192)`, `make(64, 1024, 50257)` and `make(1, 2, 2147483647)` are ok; the
last two have a product above 2147483647, which `K_GATHER_ROWS` could not index and
`K_TAKE_ALONG` does not. Rows.

## ItDeclaresAnIndexLeafAndReadsLabels

`declare` adds one leaf, "targets", an `Int32` value of the shape [6]. It requires one role,
`K_ROLE_LABELS`, with the sample shape [3], the type `Int32` and 0 classes.

## TheLossTakesOneLogProbabilityPerPosition

`Train::build_training_graph` over an `NN::Embedding` of five rows and five columns, with an
`Int32` input of the shape [2, 3], gives a loss of one element and `Int32` targets. The one
parameter has a gradient and the role `Embedding`. The operations that build the loss are not
counted; `TheLossAndItsGradientEqualTheHostComputation` checks its numbers.

## TheFactoryReadsTheModelsOutput

The objective the factory builds from an empty section declares a "targets" leaf of the shape
[6] and has the name "next_token".

## TheFactoryRefusesWhatDoesNotFit

The factory fails with `InvalidDescription` for a `smoothing` key ("objective states the key
'smoothing'"), a second published output ("one [N, T, V] output", "publishes 2"), an output of
the shape [2, 5] ("[2, 3, V] logits", "'out'"), an input sample of [4, 4, 3] ("[T] token ids
per sample") and a context of six classes ("6 token ids", "scores 5"). Rows.

## MeasureReportsThePerplexityOfTheLoss

Over a step whose loss is ln 8, `measure` writes one metric, "perplexity", that is not a
fraction and equals 8 within six rounded operations (`tolerance.hpp` of the sushicore package).

## TheOutputKeyNamesTheLogitsAmongSeveral

Over a context that also publishes "balance" of the shape [1, 1], the section `{"output":
"out"}` builds an objective. Its loss over model outputs "balance" and "out" has one element.

## TheFactoryRefusesAnOutputItCannotFind

Over the same two outputs, the factory fails with `InvalidDescription` for an empty section
("publishes 2", "name the logits with 'output'"), `"output": "logits"` ("the output 'logits'",
"none of that name among its 2"), `"output": 3` ("'output' names a published output"),
`"output": ""` ("'output'", "is empty") and `"output": "balance"` ("[2, 3, V] logits",
"'balance'", "[1, 1]"). Rows.

## ABatchWithNoLabelsRoleIsRefused

`feed` is given a default batch, which holds no target, and a pool over an
`InMemoryTensorSource`. It fails with `InvalidDescription` and the message contains "holds no
'labels' role". The source received no request, so the refusal came before any tensor was asked
for. Small.

## FeedBoundsTheInputIdsByTheRowsOfTheEmbeddingTheContextStates

The context states `input_classes` of 3 while the head scores 5 tokens, an untied head of another
width than the embedding. The factory builds the objective, and `feed` over a batch whose input
ids are 0, 1, 2, 1, 4, 0 is refused as `Incompatible` with "position 4", "is 4" and "holds 3
rows": 4 is a token the head scores and no row of the table (B-98).

## FeedAcceptsTheInputIdsTheEmbeddingHolds

The same objective and batch with the ids 0, 1, 2, 1, 2, 0 passes the input check, so `feed` goes
on to the pool, which is an empty `InMemoryTensorSource`, and fails with `InvalidDescription` and
"holds no tensor". The ids sit on the edge of the table, 2 being its last row.

## TheLossAndItsGradientEqualTheHostComputation

The model is an `Embedding` of five rows and width five, so the logits of a position are the
table row of its token. The table holds `0.3 r - 0.2 c + 0.1 r c`. The batch is two rows of three
tokens, in which token 3 occurs twice with two different labels. The step runs with SGD at a rate
of 0, so the table can be read as it was written. After one step the loss equals the mean of
`-log p(label)` over the six positions, and each element of the table's gradient equals
`(softmax - one_hot) / 6` summed by table row. The host computation is `work_on_host`; the
comparison is a float32 absolute bound from `tolerance.hpp` of the sushicore package.

## FitLowersTheLossAndReportsPerplexity

The fixture fits the bigram table to one batch for 30 epochs through `Train::Trainer` and the
objective's own feed. The report holds 30 steps and the last loss is below the first. The last
metrics hold one entry, `perplexity`, which is not a fraction and equals `exp` of the last loss.
The compile count and the report's text are not asserted.

## ALabelOutsideTheVocabularyStopsTheFirstStep

A label of 9 with five tokens is refused as `Incompatible`. The message contains "position 3", "is
9" and "holds 5 tokens".

## AnInputIdOutsideTheTableStopsTheFirstStep

An input id of 9 at position 4 with five tokens is refused as `Incompatible` before the step runs (B-98). The message contains "position 4", "is 9" and "holds 5 rows". The labels are valid, so only the input check can refuse it.

## ATwoBlockDecoderOverfitsOneBatch

In `Large_DecoderOverfit`, over the two decoders. Size (RW-166): the case took 27 s and 31 s for
400 updates on the debug build, about 75 ms an update, over the 5 s of a `medium` test, and a loss
below a tenth of its start needs the long run, so it is `large`, unchanged. Its direction is kept
as `ATwoBlockDecoderLowersTheLossOfOneBatch` in `Medium_DecoderOverfit`, which runs the same decoders
on the same batch for 40 updates, 3 s, with a warm-up of a twentieth of the run (2 updates, as 20 is of
400) and asks the last loss to be below 0.9 of the first. The first loss is near ln(64), about 4.2,
so 0.9 is a fall of 0.4, far above the rounding of a loss and out of reach of a decoder that does
not learn. Every other check, the first loss near ln(64), the perplexity falling, one compile and
as many optimizer steps as updates, runs in both. The text below describes the long run.

A typed case over two decoders, `Learned` and `Rotary`. Each has a token table of 64 rows, two
causal blocks of width 32 with two heads and a feed-forward width of 64, and a head tied to the
token table; `Learned` adds a learned position table over 16 positions and `Rotary` uses rotary
attentions. The case writes a token file into the system's temporary directory, reads it back as
one batch of four rows through `TokenDataset`, and removes the file. Training is AdamW with a
weight decay of 0.01, gradients clipped to a norm of 1, and a cosine schedule from 3e-3 to 3e-4
with 20 warm-up iterations; the parameters start from Xavier values. Over 400 updates every loss
is finite, the first is within 0.5 of ln(64), the last is below 0.1 of the first, and its
perplexity is below the first's. The step reports one compile and the optimizer 400 steps. The
state names and the decay flags are not asserted.

## OutputsOtherThanTheDeclaredShapeStopTheProcess

An objective made for `[2, 3, 5]` logits builds a training graph over a bigram model fed `[2, 4]`
ids, so the logits are `[2, 4, 5]`. `loss` stops the process; the report contains "The model
produced" and "the next-token objective was made for". It is a death test, so it is `Medium_`
(`Medium_NextTokenObjectiveDeathTest`).
