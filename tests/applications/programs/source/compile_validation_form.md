# tests/applications/programs/source/compile_validation_form.cpp


A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
a default `Apps::ValidationForm` holds no `metric_names` and no `make`, which is how a run that
does not validate is told apart.

The file needs no device and runs nothing. `test_training_run.md` covers which form a registry
returns for a type.
