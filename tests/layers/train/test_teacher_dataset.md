# tests/layers/train/test_teacher_dataset.cpp

Suites: `Small_TeacherDataset`.

Tests `Train::TeacherDataset` over one held batch and a teacher that doubles its inputs.

## ABatchHoldsTheTeachersRole

The published roles and the batch hold `teacher_logits`, twice the inputs.

## TheTeacherReadsItsOwnView

With `teacher_inputs` in the data the teacher doubles them, and the role is not published.

## ASecondReadReusesTheTeachersTensor

A second read into the same batch writes the same tensor.

## ARoleTheDataPublishesIsRefused

Data that already publishes `teacher_logits` is refused.
