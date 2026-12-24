# tests/applications/programs/source

The test sources kept in this folder. The suite prefix of a case gives its ctest label.

| File | Tests |
| --- | --- |
| `cluster_fabric.hpp` | Declares Fabric, a master and the workers a test starts over one in-process fabric. |
| `cluster_test_files.hpp` | Declares ClusterTestFiles, the training file of two replicas the cluster tests share. |
| `compile_programs_log_category.cpp` | Checks at compile time the project and the module of the programs' log category. |
| `compile_stop_request.cpp` | Checks at compile time that StopRequest is an interface with no state of its own. |
| `compile_validation_form.cpp` | Checks at compile time that a default ValidationForm names and builds nothing. |
| `prepared_inference_harness.hpp` | Declares the builder of a PreparedInference over the tiny_yolo fixture, through prepare_inference(). |
| `prepared_run_harness.hpp` | Declares the builder of a PreparedRun over the tiny_yolo fixture, through prepare_run(). |
| `role_hidden_dataset.hpp` | Declares a dataset that serves another dataset's batches without one of its roles. |
| `stop_from_ask.hpp` | Defines the stop request the program tests end a run with at a chosen update. |
| `test_adapter_merge.cpp` | Tests the merge of an adapter file into base weights and its refusals. |
| `test_teacher_build.cpp` | Tests the frozen teacher built from files and the averaged one's roles. |
| `test_pruning_run.cpp` | Tests `sushiai prune`, from its command line to a distilled smaller classifier. |
| `test_quantization_setup.cpp` | Tests quantisation-aware training of a classifier, from its float weights to exported grids. |
| `test_byte_text.cpp` | Tests the text a report prints for a count of bytes. |
| `test_cluster_run.cpp` | Tests one step of `sushiai train` over a master and a worker in one process. |
| `test_cluster_training.cpp` | Tests what `sushiai train` builds for a training file with and without a cluster. |
| `test_cluster_worker_watch.cpp` | Tests that ClusterWorkerWatch keeps the WorkerWatch contract over a real cluster. |
| `test_detection_report.cpp` | Tests the batch loop, the printout and the checks every detection report shares. |
| `test_detection_reports.cpp` | Tests the anchor, anchor-free and YOLOX detection reports over a prepared inference. |
| `test_detection_run.cpp` | Tests run_detection, the epoch loop of every detection run, over a fake family. |
| `test_detection_validation_pass.cpp` | Tests the validation pass of an anchor run: the mAP it reports and the data it refuses. |
| `test_domains.cpp` | Tests that each linked domain adds its rows beside the library's without a clash. |
| `test_epoch_loop.cpp` | Tests run_epoch_loop, the loop the trainer run and the cluster run share. |
| `test_phased_training.cpp` | Tests train_phases, which cuts a run at its thaws and rebuilds the step. |
| `test_footprint_remedies.cpp` | Tests which changes to a training file a report suggests for a footprint. |
| `test_fusion_summary.cpp` | Tests the counts a report prints for what the fusion pass did and refused. |
| `test_host_readback.cpp` | Tests that a HostReadback refreshed over a device-resident tensor returns the values written into it. |
| `test_image_input.cpp` | Tests the data block that reads one image file for `sushiai inference`. |
| `test_in_memory_worker_watch.cpp` | Tests that InMemoryWorkerWatch keeps the WorkerWatch contract and moves its own clock. |
| `test_inference_preparation.cpp` | Tests that prepare_inference() honours its two hooks and the weight file it names. |
| `test_classification_report.cpp` | Tests the calibration the classifier report prints and writes, over the rings data. |
| `test_inference_program.cpp` | Tests run_inference_file over the tiny_yolo fixture: the anchor report. |
| `test_inference_run.cpp` | Tests the report table of inference_run and the task it refuses. |
| `test_inspect_request.cpp` | Tests how the command line of `sushiai inspect` is read into a request. |
| `test_master_cluster.cpp` | Tests the master side of a cluster run: its runtime's name, its attach and its wait. |
| `test_model_export.cpp` | Tests `sushiai export` through the registries: each format's fixture comes back. |
| `test_model_inspection.cpp` | Tests the listing and the totals of a model's parameters and buffers. |
| `test_model_state_entries.cpp` | Tests that model_state_entries lists the state records of a model file without an engine. |
| `test_omitted_entries.cpp` | Tests which model states are drawn before a checkpoint is loaded into them. |
| `test_profile_arguments.cpp` | Tests that read_profile_arguments takes the --profile pair out of a command line. |
| `test_profile_session.cpp` | Tests that ProfileSession refuses a bad configuration naming its file and writes the record of a run that fails. |
| `test_rate_find_program.cpp` | Tests the range test of a training file: what it builds from, measures, refuses and prints. |
| `test_rate_find_request.cpp` | Tests how the command line of `sushiai lr-find` is read into a sweep. |
| `test_registries.cpp` | Tests that compose_registries fills the registries of an app with the library's rows. |
| `test_replica_fallback_warning.cpp` | Tests ReplicaFallbackWarning: one WARN per replica and cause, none for the master. |
| `test_replica_tensors.cpp` | Tests ReplicaTensors::list(), the order of the tensors of a replica's packs. |
| `test_row_feed.cpp` | Tests that a row feed writes the rows of a batch into a setup's inputs. |
| `test_run_checkpoint_store.cpp` | Tests RunCheckpointStore: the run checkpoint it writes and the file it removes. |
| `test_run_footprint.cpp` | Tests the bytes a prepared run is measured to hold. |
| `test_run_header_text.cpp` | Tests the update line of a run's header and the count of its learnable scalars. |
| `test_run_lifecycle.cpp` | Tests the validation, the early stop, the checkpoints and the records of a training run. |
| `test_run_preparation.cpp` | Tests that prepare_run() starts the run where the training file says. |
| `test_run_start.cpp` | Tests that a run starts from what its file states. |
| `test_served_kernel.cpp` | Tests make_served_kernel(), which builds the replica kernel one machine serves. |
| `test_signal_stop_request.cpp` | Tests SignalStopRequest: the signals it holds and the request it reports. |
| `test_trainer_run.cpp` | Tests that register_runs sets the fallback run once and adds no row. |
| `test_training_audit.cpp` | Tests sushiai audit: the file faults of each split and of each source of a mixture. |
| `test_training_cluster_section.cpp` | Tests read_training_cluster: a fallback to the master is refused under "deterministic". |
| `test_training_inspection.cpp` | Tests the dry run of a training file: what it builds from, reports, refuses and prints. |
| `test_training_program.cpp` | Tests run_training_file over the tiny_yolo fixture: the anchor row and its lifecycle. |
| `test_training_replica_model.cpp` | Tests TrainingReplicaModel and the files every replica is built from. |
| `test_training_run.cpp` | Tests the run table of training_run: the row a task picks, the fallback, and a classification run. |
| `test_training_setup.cpp` | Tests TrainingSetup, which builds what a training file describes on one engine. |
| `test_validation_pass.cpp` | Tests ValidationPass: when it is due, the weights it evaluates under and the data it refuses. |
| `test_objective_validation_pass.cpp` | Tests the validation pass of the fallback run: what it measures over the tiny run. |
| `test_vision_training_runs.cpp` | Tests the anchor and anchor-free run rows over a prepared run of the tiny_yolo fixture. |
| `test_weights_export.cpp` | Tests the formats a weights export writes and that a refused export writes no file. |
| `test_weights_import.cpp` | Tests the containers a weights import reads and that a failed import writes no file. |
| `test_work_sharing_setting.cpp` | Tests that apply_work_sharing hands a training file's sharing to the engine. |
| `test_worker_arguments.cpp` | Tests read_worker_arguments, which sorts the command line of sushiai_worker. |
| `test_worker_join_options.cpp` | Tests worker_join_options(), which takes the secret of the training file. |
| `tiny_run_files.hpp` | Declares the training file the split-step tests share over the tiny run's model. |
| `validated_tiny_run.hpp` | Declares the engine fixture the validation pass tests share over the tiny run. |
| `tiny_yolo_files.hpp` | Declares the tiny_yolo files and runs the program tests share. |
| `worker_watch_contract.hpp` | Declares WorkerWatchContract, the promises every WorkerWatch keeps. |
