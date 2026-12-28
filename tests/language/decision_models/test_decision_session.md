# tests/language/decision_models/test_decision_session.cpp

Suites: `Medium_DecisionSession`.

Tests `DecisionSession` of `modules/language/decision_models/include/SushiAI/language/decision_models/decision_session.hpp`. The cases read the example files of
`applications/examples/decision_model/` from `SA_REPOSITORY_ROOT` and write small decision files
under a scratch directory. The first hands the session registries that hold no row, the others the
rows `language/registration` and `train` register. The session trained
end to end is checked in `test_calibrate_decision_model.cpp`.

## ASessionRefusesAFileThatStatesAScheduleOrAStart

`Medium_`. A training file with a `schedule` and one with a `resume` path each fail
`DecisionSession::make` with `Unsupported`, naming the key, before any row of the model file is
looked up; the registries the cases pass are empty.

## AnUntrainedSessionAnswersTheQuestionsOfABatchDifferently

`Medium_`. A session that has run no training step predicts one drawn batch of 16 questions, and the
least yes-or-no logit is below the largest. Weights of zero give every question the logit 0, and no
gradient reaches anything but the biases, so such a session never learns.

## ASessionRefusesATrainingFileWithAVocabularyPastTheEmbedding

`Medium_`. The records of one drawn batch are written again under a vocabulary of 33 ids, one past the
32 rows of the example model's embedding; every id is still below 32. `DecisionSession::make` over the
file fails with `Incompatible`, naming the role `options` and both counts.

## FitAndPredictRefuseAFileWithAVocabularyPastTheEmbedding

`Medium_`. A session made over a file of 32 ids fails `fit` and `predict` over the file of 33 with the
same refusal, before a step runs.
