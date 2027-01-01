# Changelog

## Unreleased

- 2027-01-01 — deps: Changed the pinned SushiBLAS to v0.9.0, whose convolution, fp16 products and Mish kernel the detectors run on (`sushistack.deps.toml`).
- 2027-01-01 — c_api: Added `sushiai_precision_t` and the `precision` of `sushiai_detector_options_t`, so a C program detects in fp16; the ABI version is 2, a breaking change (`vision_c.h`).
- 2027-01-01 — deps: Changed the pinned SushiRuntime to v0.14.0, the release SushiBLAS v0.9.0 is built on (`sushistack.deps.toml`).
- 2027-01-01 — inference: Changed the detection decoders to decode boxes and scores on the device; `DetectionDecoder` gains `make_output_stage`, and `bind` reads a step traced with it, a breaking change (`detection_decoder.hpp`).
- 2027-01-01 — inference: Added `HostReadback::bind_indices`, which copies an INT64 output (`host_readback.hpp`).
- 2027-01-01 — train: Added `OutputStage` and `GraphOptions::output_stage`, which let an evaluation graph publish what it computes from the outputs of its model (`output_stage.hpp`).
- 2027-01-01 — graph: Added `GraphBuilder::free_box_decode`, `anchor_decode` and `top_rows`, all gradient barriers (`builder.hpp`, `anchor_slot.hpp`).
- 2027-01-01 — device_kernels: Added the kernels that decode anchor-free levels and anchor slots and choose the largest values of a row (`detection_decode_kernels.hpp`).
- 2027-01-01 — exporters: Added the format `onnx_primitive`, which writes Mish and the leaky ReLU in Sigmoid, Relu and arithmetic and folds the normalisations, for edge runtimes (`onnx_export.hpp`).
- 2027-01-01 — exporters: Fixed the outputs of an exported ONNX file, which stated no shape, so that the ONNX checker refused the file (`onnx_export.cpp`).
- 2027-01-01 — exporters: Added `mish` and `leaky_relu` to the ONNX exporter, so YOLOv4 exports to ONNX (`onnx_row_table.cpp`).
- 2027-01-01 — importers: Added `LeakyRelu` and the fusion of the nodes of a Mish or a leaky ReLU into one row (`onnx_fusion.hpp`).
- 2027-01-01 — programs: Added `--precision <fp32 | fp16>` to `sushiai inference`; `fp16` runs the forward pass from a half copy of the weights (`inference.cpp`).
- 2027-01-01 — graph: Added `InferencePrecisionPolicy`, which narrows a whole forward pass, and `narrow_parameters`, which takes the casts of the weights out of it (`inference_precision.hpp`, `parameter_narrowing.hpp`).
- 2027-01-01 — graph: Added `PrecisionQuery::channel_factor`; a convolution whose channels do not divide by 8 keeps its type under `fp16`, where half is slower (`precision.hpp`).
- 2027-01-01 — train: Added `GraphOptions::narrow_parameters`; `EvaluationStep::make` then computes from a converted copy of the state (`steps.hpp`).
- 2027-01-01 — nn: Added `ModelState::converted_for`, a copy of a state in the element types of a graph (`model_state.hpp`).
- 2027-01-01 — inference: Added the `precision` of `DetectionSession::create` and of `ViewModel` (`detection_session.hpp`, `step_views.hpp`).
- 2027-01-01 — inference: Added a `HostReadback` built on a backend, which copies every output in one recording into pinned memory; reports, sessions and views use it (`host_readback.hpp`).
- 2027-01-01 — graph: Changed `fuse_convolutions` to take half convolutions and to run before the casts, so an `fp16` run fuses them (`convolution_fusion.hpp`).
- 2027-01-01 — graph: Added `GraphBuilder::mish` and its gradient, one kernel each, and fused them into convolutions and batch normalisations (`builder.hpp`).
- 2027-01-01 — nn: Changed `Mish` to emit one node in place of SOFTPLUS, TANH and MUL (`mish.hpp`).
- 2027-01-01 — benchmarks: Added `detector_peers`, which times SushiAI beside Ultralytics and Darknet, and the page of its results (`run_peers.py`, `BENCHMARKS.md`).
- 2027-01-01 — config: Raised the training file to version 9 with the `product_precision` key, a breaking change; older files still read (`train_config.hpp`).
- 2027-01-01 — programs: Added `--product-precision` to `sushiai inference`; `tensor_float32` lets a device round each float32 factor to 11 bits (`inference.cpp`).
- 2027-01-01 — execution: Changed a recording to plan only kernels a command graph can hold, however it is submitted, so both ways give the same bytes (`runtime_execution_backend.cpp`).
- 2027-01-01 — inference: Changed a report to run the one-to-one copy of an end-to-end head alone and to keep its best rows, with no suppression (`free_detection_decoder.hpp`).
- 2027-01-01 — detect: Added `LabelledBoxes` and the overloads of `select_nms_detections` and `select_top_detections` that take it (`labelled_boxes.hpp`).
- 2027-01-01 — nn: Added `Trace::omit_training_results()`, which lets a node give `K_NO_VALUE` for a result only training reads (`trace.hpp`, `node.hpp`).
- 2027-01-01 — train: Added `GraphOptions::omit_training_results` to the evaluation graph; the state still holds every parameter (`steps.hpp`).
- 2027-01-01 — training: Added `FreeDeviceAssignment`, which gives the anchors of an anchor-free head their boxes in kernels; `sushiai train` uses it (`free_device_assignment.hpp`).
- 2027-01-01 — training: Added `TargetAssignment`, which `TwoPassDetectionStep` drives on the host or the device (`target_assignment.hpp`).
- 2027-01-01 — device_kernels: Added the kernels of the task-aligned assignment, from the decode of the ports to the leaves of the loss (`assignment_kernels.hpp`).
- 2027-01-01 — training: Changed the box, distribution and class terms of an anchor-free level to one node each, `K_FREE_BOX_LOSS` and `K_LOGISTIC_LOSS` (`free_detection_loss.cpp`).
- 2027-01-01 — graph: Added `GraphBuilder::logistic_loss` and `free_box_loss` with their gradients, and the table that lowers them (`lowering/detection_loss.hpp`).
- 2027-01-01 — device_kernels: Changed `record_sgd_fused_plain` and `record_sgd_fused_momentum` to take a span of `SGDSlot`, a breaking change; one task moves up to 16 tensors (`optim_kernels.hpp`).
- 2027-01-01 — graph: Changed the running statistics of a step to move in one kernel for up to 16 of them, through `record_blends` (`buffer_update_recorder.cpp`).
- 2027-01-01 — graph: Added `fuse_convolutions`, which replaces IM2COL, a product, a bias and an activation, and both gradients, by nodes that read the image (`convolution_fusion.hpp`).
- 2027-01-01 — graph: Added `fuse_batch_norms`, which puts the SiLU or the leaky ReLU behind a batch normalisation into its kernels (`batch_norm_fusion.hpp`).
- 2027-01-01 — graph: Added `fold_batch_norms`, so an evaluation graph folds a convolution and a batch normalisation a model lists apart (`norm_folding.hpp`).
- 2027-01-01 — graph: Changed `fuse` to write one concatenation for a sum of padded slices that fill the channels once each (`slice_sum_joining.cpp`).
- 2027-01-01 — device_kernels: Replaced the batch-norm mean, deviation and product launchers by `record_batchnorm_statistics` and `record_batchnorm_gradient_sums`, a breaking change (`graph_kernels.hpp`).
- 2027-01-01 — detect: Added `check_box_delta`; an anchor objective of `squared_error` over an activated head is refused before a run starts (`head_delta.hpp`).
- 2027-01-01 — examples: Fixed the yolov7-tiny example, whose box loss had no delta for its heads, so that its first step stopped the process (`train.json`).
- 2026-12-31 — cli: Changed the default SYCL toolchain from `intel-llvm` to `sushisycl`, which `sa setup` installs; `sa toolchain intel-llvm` keeps the former one (`CLI_GUIDE.md`).
- 2026-12-31 — cli: Changed the name of a build tree from `default-<type>` to `<toolchain>-<type>` and its flags, such as `sushisycl-release-asan`; a tree with the old name is used on (`build_trees.py`).
- 2026-12-31 — cli: Fixed `sa setup` on Linux leaving out `libgmock-dev`, without which the tests do not compile (`sushistack.deps.toml`).
- 2026-12-31 — cli: Fixed `sa setup` on Linux installing `libturbojpeg0-dev`, which lacks the `jpeglib.h` the decoder includes; it installs `libjpeg-dev` (`sushistack.deps.toml`).
- 2026-12-31 — deps: Changed the pinned SushiBLAS to v0.7.2, which is built on the pinned SushiRuntime v0.13.2 (`sushistack.deps.toml`).
- 2026-12-31 — deps: Changed the pinned SushiRuntime to v0.13.2, whose runtimes have SYCL contexts of their own: arguments of two no longer mix, and a kernel cannot read USM of a `sycl::queue` you made (`sushistack.deps.toml`).
- 2026-12-30 — deps: Changed the pinned SushiRuntime to v0.13.1, which lists a GPU before the processor on SushiSYCL and AdaptiveCpp too (`sushistack.deps.toml`).
- 2026-12-30 — ci: Added a job that builds SushiAI on SushiSYCL, on Linux and Windows, and runs its tests as often as the workflow's input `repeat` says, once by default (`ci.yml`).
- 2026-12-30 — cli: Changed `sa devices` to name what the chosen toolchain lacks for each GPU, and no toolkit it does not use (`cli.py`).

## v0.5.0 — 2026-12-29

- 2026-12-29 — docs: Fixed pages that said a step re-arms its own state, that the compile count is the demo's last line and that no file names a SYCL type (`LOWERING.md`, `ARCHITECTURE.md`).
- 2026-12-29 — execution: Changed the default of `StepSubmission` and of the `replay` key to one command graph, after both ways trained the same bytes on an RTX 3080 Ti (`step_submission.hpp`).
- 2026-12-29 — deps: Raised SushiRuntime to v0.13.0 and SushiBLAS to v0.7.1 (`cli/sushistack.deps.toml`).
- 2026-12-28 — execution: Added `StepSubmission` and `StepTasks::expect_many_replays()`; a compiled step runs as one command graph of the device when its backend asks for it (`step_submission.hpp`).
- 2026-12-28 — execution: Added `RuntimeBackend::step_submission()`, a breaking change for a class that implements the port (`runtime_backend.hpp`).
- 2026-12-28 — eager: Added the replay of `RegionExecutor`'s graph as one command graph, for a backend that asks for it (`region_executor.cpp`).
- 2026-12-28 — config: Raised the training file to version 8 with the `replay` key, a breaking change; true lets a step run as one command graph, and older files still read (`train_config.hpp`).
- 2026-12-28 — programs: Changed the programs that train, and the replicas of a cluster run, to follow the `replay` key; the header of a run prints it (`replay_setting.hpp`).
- 2026-12-28 — examples: Added `--replay on|off` to `sa demo mlp`, whose result says how the last step reached the device (`demo_mlp.cpp`).
