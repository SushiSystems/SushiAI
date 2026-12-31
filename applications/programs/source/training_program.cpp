/**************************************************************************/
/* training_program.cpp                                                   */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file training_program.cpp
 * @brief Defines the assembly `sushiai train` runs once it holds a parsed training file.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "training_program.hpp".
 */

#include "training_program.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/eager/step.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/io/run_progress.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/version.hpp>
#include <SushiAI/execution/runtime_backend.hpp>
#include <SushiAI/io/adapter_checkpoint.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/io/run_checkpoint.hpp>
#include <SushiAI/optim/rate_schedule.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiBLAS/core/version.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiLog/text/text_format.hpp>
#include "cluster_training.hpp"
#include "phased_training.hpp"
#include "registries.hpp"
#include "run_header_text.hpp"
#include "run_preparation.hpp"
#include "run_start.hpp"
#include "training_setup.hpp"
#include "work_sharing_setting.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Returns what the header prints for the rate of the run. */
            [[nodiscard]] std::string describe_rate(const Optim::RateSchedule* schedule)
            {
                if (schedule == nullptr)
                    return "the optimizer's own";

                return schedule->describe();
            }

            /**
             * @brief Creates the folders the checkpoints of @p spec are written to, so a run
             *        that cannot write them fails before it trains.
             */
            [[nodiscard]] Status prepare_checkpoint_folder(const Config::TrainSpec& spec)
            {
                for (const std::filesystem::path* file :
                     {&spec.checkpoint, &spec.adapter_checkpoint})
                {
                    const std::filesystem::path folder = file->parent_path();
                    if (file->empty() || folder.empty())
                        continue;

                    std::error_code failure;
                    std::filesystem::create_directories(folder, failure);
                    SA_FAIL_IF(failure, StatusCode::InvalidFile,
                               "could not create '{}', the folder of the checkpoint: {}",
                               folder.string(), failure.message());
                }

                return Status();
            }
        } // namespace

        namespace
        {
            /** @brief Trains a file with a cluster section: what the runtime backend supplies. */
            using ClusterTraining = std::function<Result<RunSummary>(
                PreparedRun&, SushiRuntime::span<const Optim::ParameterSlot>)>;

            /**
             * @brief Runs the whole training file on @p backend.
             * @param cluster_training Trains a file with a cluster section; a file without one
             *        never calls it.
             * @param stop Asked behind each update whether the run ends; null never ends it.
             */
            [[nodiscard]] Result<TrainingOutcome> train_file(
                std::string_view origin, const Config::TrainSpec& spec,
                ExecutionBackend& backend, const ClusterTraining& cluster_training,
                const StopRequest* stop)
            {
                SA_TRY(Config::check_start(spec, origin));
                SA_TRY(prepare_checkpoint_folder(spec));
                // Set before any graph is built, as Engine::set_work_sharing requires.
                apply_work_sharing(spec, backend.engine());
                backend.engine().set_product_precision(spec.product_precision);
                SA_TRY_ASSIGN(const Config::ModelSpec model_spec,
                              Config::load_model(spec.model_path));

                // Everything below is picked by string, not by type; see the programs README.

                SA_TRY_ASSIGN(const Registries registries, compose_registries());

                // A cluster's master runs no graph; its pool holds the results the exchange writes.
                const SetupScope scope =
                    spec.cluster.is_null() ? SetupScope::Step : SetupScope::Results;
                SA_TRY_ASSIGN(const std::unique_ptr<RunBuild> build,
                              prepare_run(registries, origin, spec, model_spec, backend, scope));
                TrainingSetup& setup = build->setup();
                const Optim::RateSchedule* const schedule = build->schedule();
                // The run is a row or the fallback run; see applications/programs/README.md.
                PreparedRun& prepared = build->prepared();
                const Data::Dataset& dataset = setup.dataset();
                const NN::ModelGraph& model = setup.model();
                const Train::TrainingGraph& built = setup.built();
                const IO::RunProgress& start = prepared.start;

                std::cout << "sushiai train\n"
                          << "----------------------------------------------------------------\n"
                          << "SushiAI    : " << SushiAI::version_string()
                          << " on SushiBLAS " << SUSHIBLAS_VERSION_STRING << "\n"
                          << SushiLog::format_text("Config     : {}\n", origin)
                          << SushiLog::format_text(
                                 "Model      : {} ({} layers, {} learnable scalars)\n",
                                 spec.model_path.string(), model.size(),
                                 learnable_scalars(setup.state().entries()))
                          << SushiLog::format_text("Weights    : {}\n", describe_start(spec))
                          << SushiLog::format_text("Objective  : {}\n", setup.objective().name())
                          << SushiLog::format_text("Data       : {} ({} x {})\n",
                                                     dataset.name(), dataset.batch_count(),
                                                     dataset.batch_size())
                          << SushiLog::format_text("Optimizer  : {}\n", spec.optimizer_type)
                          << SushiLog::format_text("Rate       : {}\n", describe_rate(schedule))
                          << SushiLog::format_text("Update     : {}\n",
                                                     describe_update(spec.grad_accum_steps))
                          << SushiLog::format_text("Average    : {}\n",
                                                     build->average_description())
                          << SushiLog::format_text(
                                 "Graph      : {} IR nodes over {} values\n",
                                 built.graph.node_count(), built.graph.value_count())
                          << SushiLog::format_text("Sharing    : {}\n",
                                                     Config::work_sharing_name(spec.work_sharing))
                          << SushiLog::format_text("Replay     : {}\n",
                                                     spec.replay ? "on" : "off")
                          << SushiLog::format_text("Precision  : {}\n",
                                                     setup.controls().describe())
                          << SushiLog::format_text(
                                 "Products   : {}\n",
                                 Config::product_precision_name(spec.product_precision))
                          << SushiLog::format_text("Seed       : {}\n", start.seed)
                          << SushiLog::format_text("Schedule   : {} epochs\n\n", spec.epochs);

                SA_FAIL_IF(!spec.cluster.is_null()
                               && spec.checkpoint_every.unit != Config::CheckpointUnit::None,
                           StatusCode::Unsupported,
                           "'{}' states 'checkpoint_every' and a 'cluster' section; a cluster run "
                           "writes its checkpoint at the end only",
                           origin);
                SA_FAIL_IF(!spec.cluster.is_null() && !spec.multi_scale.is_null(),
                           StatusCode::Unsupported,
                           "'{}' states 'multi_scale' and a 'cluster' section; a cluster run "
                           "trains at the data's size",
                           origin);
                SA_FAIL_IF(!spec.cluster.is_null() && !spec.sam.is_null(),
                           StatusCode::Unsupported,
                           "'{}' states 'sam' and a 'cluster' section; a cluster run takes one "
                           "pass a step",
                           origin);
                SA_FAIL_IF(!spec.cluster.is_null() && build->averaged_weights() != nullptr,
                           StatusCode::Unsupported,
                           "'{}' states 'ema' or a schedule-free optimizer and a 'cluster' "
                           "section; a cluster run keeps no weight average",
                           origin);
                SA_FAIL_IF(!spec.cluster.is_null() && (spec.save_on_signal || stop != nullptr),
                           StatusCode::Unsupported,
                           "'{}' states 'save_on_signal' and a 'cluster' section; a cluster run "
                           "writes its checkpoint at the end only",
                           origin);
                // A file with a cluster section trains over its replicas; see cluster_training.hpp.
                const bool clustered = !spec.cluster.is_null();
                const PhaseTraining train_phase = [&](PreparedRun& run) -> Result<RunSummary>
                {
                    if (!clustered)
                        return run_training(registries.runs, spec.objective_type, backend, run);

                    const std::vector<Optim::ParameterSlot>& held = build->setup().parameters();
                    return cluster_training(run, SushiRuntime::span<const Optim::ParameterSlot>(
                                                     held.data(), held.size()));
                };
                SA_TRY_ASSIGN(const PhasedSummary phased,
                              train_phases(*build, train_phase, clustered, stop));
                const RunSummary& summary = phased.last;

                // A thaw rebuilt the step, so what follows reads the build again.
                TrainingSetup& trained = build->setup();
                Optim::Optimizer& final_optimizer = build->optimizer();
                PreparedRun& final_run = build->prepared();

                // CTest pins this line's shape, as in `sa demo mlp`; see the programs README.
                std::cout << SushiLog::format_text("\ncompiles: {}\n", phased.compiles);
                if (summary.interrupted)
                    std::cout << SushiLog::format_text(
                        "interrupted: a resumed run goes on at batch {} of epoch {}\n",
                        summary.progress.batch, summary.progress.epoch);

                if (!spec.checkpoint.empty())
                {
                    {
                        SA_ZONE("io", "checkpoint");
                        SA_TRY(IO::save_run_checkpoint(spec.checkpoint, trained.state(),
                                                       final_optimizer, summary.progress,
                                                       final_run.keepers));
                    }
                    std::cout << SushiLog::format_text(
                        "wrote {} ({} scalars)\n", spec.checkpoint.string(),
                        learnable_scalars(trained.state().entries()));
                }

                // The state holds the averages while the file is written, and its own after.
                if (!spec.averaged_weights.empty())
                {
                    {
                        SA_ZONE("io", "checkpoint");
                        SA_TRY(Optim::with_evaluation_weights(
                            build->averaged_weights(), backend, [&]()
                            {
                                return IO::save_checkpoint(spec.averaged_weights, trained.state());
                            }));
                    }
                    std::cout << SushiLog::format_text("wrote {} (averaged weights)\n",
                                                         spec.averaged_weights.string());
                }

                if (!spec.adapter_checkpoint.empty())
                {
                    {
                        SA_ZONE("io", "checkpoint");
                        SA_TRY(IO::save_adapter_checkpoint(spec.adapter_checkpoint,
                                                           trained.state()));
                    }
                    std::cout << SushiLog::format_text("wrote {} (adapters)\n",
                                                         spec.adapter_checkpoint.string());
                }

                return TrainingOutcome{summary, final_optimizer.step_count()};
            }
        } // namespace

        Result<TrainingOutcome> run_training_file(std::string_view origin,
                                                  const Config::TrainSpec& spec,
                                                  ExecutionBackend& backend,
                                                  const StopRequest* stop)
        {
            SA_FAIL_IF(!spec.cluster.is_null(), StatusCode::Unsupported,
                       "the training file has a 'cluster' section, and the backend of this run "
                       "has no runtime to attach the cluster to");
            return train_file(origin, spec, backend,
                              [](PreparedRun&, SushiRuntime::span<const Optim::ParameterSlot>)
                                  -> Result<RunSummary>
                              {
                                  SA_FAIL_IF(true, StatusCode::Unsupported,
                                             "a backend with no runtime cannot train a cluster");
                                  return RunSummary();
                              },
                              stop);
        }

        Result<TrainingOutcome> run_training_file(std::string_view origin,
                                                  const Config::TrainSpec& spec,
                                                  RuntimeBackend& backend,
                                                  const StopRequest* stop)
        {
            return train_file(origin, spec, backend,
                              [&backend](PreparedRun& run,
                                         SushiRuntime::span<const Optim::ParameterSlot> slots)
                                  -> Result<RunSummary>
                              {
                                  return run_cluster_training(backend, run, slots);
                              },
                              stop);
        }
    } // namespace Apps
} // namespace SushiAI
