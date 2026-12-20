# tests/core/optim/test_newton_schulz.cpp


Suites: `Small_NewtonSchulz`, `Small_NewtonSchulzShape`, `Small_NewtonSchulzSchedule`.

Tests `Optim::NewtonSchulz` of `newton_schulz.hpp` on the host backend. The oracle is
`MuonTest::orthogonalised` of `muon_reference.hpp`: five steps of
`X <- 3.4445 X + (-4.7750 A + 2.0315 A A) X` with `A = X X^T`, in double, on the transpose of a
tall matrix. A float32 result is compared within 4096 unit roundoffs of float: one step multiplies
an error by at most 3.4445, five steps by less than 512, and each step adds fewer than eight.

## NewtonSchulzTest

Holds the host backend. `make_matrix` allocates a matrix and writes its elements; `iterate` makes
the iteration, records it with `Detail::record_and_run`, runs it and returns the elements of
`result()` and the task count `record()` reported. `iterate_with` does the same for a schedule of
triples, and checks `round_count()` against the schedule and `task_count()` against what
`record()` returned.

## TheResultFollowsTheQuinticIteration

For a wide 2 by 3 matrix, a tall 3 by 2 matrix and a square 2 by 2 matrix, each with a Frobenius
norm below 1, the result equals the oracle within the tolerance.

## ATensorOfAnotherRankIsRefused

`make` over a tensor of rank 1 fails with `InvalidDescription` and "rank 1".

## AnIntegerMatrixIsRefused

`make` over an int32 matrix fails with `InvalidDescription` and "float32 or float64".

## TheIterationReportsFiveTasksAStep

`record` over a 2 by 2 matrix returns 25.

## AFloat64MatrixIsIteratedInFloat64

A float64 2 by 2 matrix gives the oracle's result within 4096 unit roundoffs of double.

## TheResultFollowsTheRoundsOfTheSchedule

One row per matrix and number of rounds: one round over a wide 2 by 3 matrix, two over a tall
3 by 2 one, eight over the wide one and nine over a square 2 by 2 one, all float64. The schedule
is `MuonTest::polar_express(rounds)`, the triples the reference of Polar Express lists with its
factor 1.01 on the first seven, and the oracle is `MuonTest::iterated`, the same rounds in double
with its own matrix products. The result equals it within 2097152 unit roundoffs of double: a
round sums terms below 48 over at most eight products, so it rounds within 512 roundoffs, and the
rounds after it multiply that by less than 2000 in all. `record()` returns 5, 11, 41 and 45
tasks: five a round, and one more after an even number of rounds, which copies the result out of
the caller's matrix.

## AScheduleOfNoRoundIsRefused

`make` with an empty schedule fails with `InvalidDescription` and "at least one round".
