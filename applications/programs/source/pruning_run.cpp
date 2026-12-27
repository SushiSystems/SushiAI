/**************************************************************************/
/* pruning_run.cpp                                                        */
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
 * @file pruning_run.cpp
 * @brief Ranks, narrows and writes the model of `sushiai prune`.
 * @author Mustafa Garip
 */

#include "pruning_run.hpp"

#include <algorithm>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/model_writer.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/train/batch_feed.hpp>
#include <SushiAI/train/channel_group.hpp>
#include <SushiAI/train/channel_importance.hpp>
#include <SushiAI/train/cubic_sparsity.hpp>
#include <SushiAI/train/pruned_state.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/structured_pruner.hpp>
#include <SushiAI/train/training_graph.hpp>

#include "command_line.hpp"
#include "training_setup.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief A model, its declared graph and its state. */
            struct LoadedModel
            {
                std::unique_ptr<NN::ModelGraph> model; /**< The graph of the rows. */
                std::unique_ptr<NN::ModelState> state; /**< Its parameters and buffers. */
            };

            /** @brief Builds @p spec, declares its parameters and creates its state. */
            [[nodiscard]] Result<LoadedModel> declare_model(const Config::ModelSpec& spec,
                                                            const Registries& registries,
                                                            ExecutionBackend& backend)
            {
                SA_TRY_ASSIGN(NN::ModelGraph built, NN::build_model(registries.nodes, spec));
                LoadedModel loaded;
                loaded.model = std::make_unique<NN::ModelGraph>(std::move(built));
                SA_TRY(Train::declare_parameters(*loaded.model, spec.input_shape,
                                                 spec.input_dtype));
                SA_TRY_ASSIGN(NN::ModelState state,
                              NN::ModelState::create(backend.engine(), *loaded.model));
                loaded.state = std::make_unique<NN::ModelState>(std::move(state));
                return std::move(loaded);
            }

            /** @brief Returns the values of @p tensor as doubles. */
            [[nodiscard]] Result<std::vector<double>> values_of(const SushiBLAS::Tensor& tensor)
            {
                return read_reals(tensor);
            }

            /** @brief Ranks each group's channels by the norm of the producer's weight. */
            [[nodiscard]] Result<std::vector<std::vector<double>>> rank_by_magnitude(
                const std::vector<Train::ChannelGroup>& groups, NN::ModelState& state)
            {
                std::vector<std::vector<double>> scores;
                for (const Train::ChannelGroup& group : groups)
                {
                    SA_TRY_ASSIGN(SushiBLAS::Tensor* const weight,
                                  state.tensor(std::to_string(group.producer) + ".weight"));
                    SA_TRY_ASSIGN(const std::vector<double> values, values_of(*weight));
                    scores.push_back(Train::magnitude_scores(values, group.channels));
                }

                return scores;
            }

            /**
             * @brief Returns the step that ranks the channels of @p model on the loss of @p file.
             *
             * Takes the data, the loss and the layout of the step from @p file. Any other key
             * keeps its default, under which each row has the gradient of its own weight, in
             * float32 and unscaled.
             */
            [[nodiscard]] Config::TrainSpec ranking_spec(const Config::TrainSpec& file,
                                                         const std::filesystem::path& model)
            {
                Config::TrainSpec spec;
                spec.model_path = model;
                spec.base = file.base;
                spec.data = file.data;
                spec.objective_type = file.objective_type;
                spec.objective_attributes = file.objective_attributes;
                spec.teacher = file.teacher;
                spec.fusion = file.fusion;
                spec.rematerialise = file.rematerialise;
                return spec;
            }

            /** @brief Ranks each group's channels by |w dL/dw| over the training file's data. */
            [[nodiscard]] Result<std::vector<std::vector<double>>> rank_by_taylor(
                const PruneRequest& request, const Config::ModelSpec& model_spec,
                const Registries& registries, ExecutionBackend& backend,
                const std::vector<Train::ChannelGroup>& groups)
            {
                SA_TRY_ASSIGN(const Config::TrainSpec file, Config::load_train(request.training));
                const Config::TrainSpec spec = ranking_spec(file, request.model);
                SA_TRY_ASSIGN(const std::unique_ptr<TrainingSetup> setup,
                              TrainingSetup::make(registries, spec, model_spec, backend, 0));
                SA_TRY(IO::load_checkpoint(request.weights, setup->state()));
                const Train::TrainingGraph& built = setup->built();
                SA_TRY_ASSIGN(const std::unique_ptr<Graph::CompiledStep> step,
                              Graph::CompiledStep::compile(backend, built.graph, setup->pool()));

                std::vector<std::vector<double>> scores;
                for (const Train::ChannelGroup& group : groups)
                    scores.emplace_back(static_cast<std::size_t>(group.channels), 0.0);

                const Train::FedLeaves leaves{built.spec.inputs, built.leaves,
                                              built.extra_inputs.leaves()};
                Data::Batch batch;
                std::vector<Train::NamedFeed> feeds;
                Data::begin_run(setup->dataset(), 1);
                Data::begin_epoch(setup->dataset(), 0);
                const std::size_t count = std::min<std::size_t>(
                    static_cast<std::size_t>(request.batches), setup->dataset().batch_count());
                for (std::size_t b = 0; b < count; ++b)
                {
                    SA_TRY(setup->dataset().read(b, batch));
                    SA_TRY(Train::feed_batch(backend, batch, setup->objective(), leaves,
                                             setup->pool(), feeds));
                    SA_TRY(step->run());

                    for (std::size_t g = 0; g < groups.size(); ++g)
                    {
                        const std::string name =
                            std::to_string(groups[g].producer) + ".weight";
                        for (const Train::ParameterBinding& binding : built.parameters)
                        {
                            if (binding.name != name)
                                continue;

                            SA_TRY_ASSIGN(const std::vector<double> weight,
                                          values_of(setup->pool().tensor(binding.value)));
                            SA_TRY_ASSIGN(const std::vector<double> gradient,
                                          values_of(setup->pool().tensor(binding.gradient)));
                            Train::add_taylor_scores(weight, gradient, scores[g]);
                        }
                    }
                }

                return std::move(scores);
            }

            /** @brief Refuses an output that exists unless the request replaces it. */
            [[nodiscard]] Status check_output(const std::filesystem::path& path,
                                              IO::ExistingFiles existing)
            {
                std::error_code ignored;
                SA_FAIL_IF(existing == IO::ExistingFiles::Refuse &&
                               std::filesystem::exists(path, ignored),
                           StatusCode::InvalidDescription,
                           "'{}' exists; pass --force to replace it", path.string());
                return Status();
            }

            /** @brief Ranks, narrows and writes; prune_model() guards the engine's throws. */
            [[nodiscard]] Result<PruneReport> prune(const PruneRequest& request,
                                                    const Registries& registries,
                                                    ExecutionBackend& backend)
            {
                PruneReport report;
                report.model = request.output / "model.json";
                report.weights = request.output / "weights.sushi";
                SA_TRY(check_output(report.model, request.existing));
                SA_TRY(check_output(report.weights, request.existing));

                SA_TRY_ASSIGN(const Config::ModelSpec spec, Config::load_model(request.model));
                SA_TRY_ASSIGN(LoadedModel whole, declare_model(spec, registries, backend));
                SA_TRY(IO::load_checkpoint(request.weights, *whole.state));
                SA_TRY_ASSIGN(const std::vector<Train::ChannelGroup> groups,
                              Train::find_channel_groups(spec, *whole.state));
                SA_FAIL_IF(groups.empty(), StatusCode::InvalidDescription,
                           "'{}' holds no linear or conv2d chain that can be narrowed",
                           request.model.string());

                std::vector<std::vector<double>> scores;
                if (request.training.empty())
                {
                    SA_TRY_ASSIGN(scores, rank_by_magnitude(groups, *whole.state));
                }
                else
                {
                    SA_TRY_ASSIGN(scores, rank_by_taylor(request, spec, registries, backend,
                                                         groups));
                }

                SA_TRY_ASSIGN(const double share,
                              Train::stage_sparsity(request.sparsity, request.stage,
                                                    request.stages));
                SA_TRY_ASSIGN(const Train::KeptChannels kept,
                              Train::keep_channels(groups, scores, share));
                SA_TRY_ASSIGN(const Config::ModelSpec narrowed,
                              Train::narrow_model(spec, groups, kept));
                SA_TRY_ASSIGN(LoadedModel small, declare_model(narrowed, registries, backend));
                SA_TRY(Train::copy_kept_state(*whole.state, *small.state, spec, groups, kept));

                SA_TRY_ASSIGN(const std::string text, Config::write_model(narrowed));
                std::error_code made;
                std::filesystem::create_directories(request.output, made);
                std::ofstream file(report.model, std::ios::binary | std::ios::trunc);
                file << text;
                file.close();
                SA_FAIL_IF(!file, StatusCode::InvalidFile, "'{}' cannot be written",
                           report.model.string());
                SA_TRY(IO::save_checkpoint(report.weights, *small.state));

                for (std::size_t g = 0; g < groups.size(); ++g)
                    report.rows.push_back(PrunedRow{
                        groups[g].producer, groups[g].channels,
                        static_cast<std::int64_t>(kept[g].size())});

                return std::move(report);
            }

            /** @brief Lists the flags of `sushiai prune`. */
            constexpr FlagRule K_FLAGS[] = {
                {"--force", {}, {}},           {"--output", {}, "value"},
                {"--training", {}, "value"},   {"--sparsity", {}, "value"},
                {"--batches", {}, "value"},    {"--stage", {}, "value"},
                {"--stages", {}, "value"},
            };

            /** @brief Sets the option @p word names, one of K_FLAGS. */
            [[nodiscard]] Status set_option(const CommandWord& word, PruneRequest& request)
            {
                if (word.flag == "--force")
                    request.existing = IO::ExistingFiles::Replace;
                else if (word.flag == "--output")
                    request.output = word.text;
                else if (word.flag == "--training")
                    request.training = word.text;
                else if (word.flag == "--sparsity")
                    return read_flag_number(word.flag, word.text, request.sparsity);
                else if (word.flag == "--batches")
                    return read_flag_number(word.flag, word.text, request.batches);
                else if (word.flag == "--stage")
                    return read_flag_number(word.flag, word.text, request.stage);
                else
                    return read_flag_number(word.flag, word.text, request.stages);

                return Status();
            }
        } // namespace

        Result<PruneRequest> read_prune_request(
            SushiRuntime::span<const std::string_view> arguments)
        {
            const CommandSyntax syntax{"prune", K_PRUNE_USAGE_LINE, K_FLAGS};
            SA_TRY_ASSIGN(const std::vector<CommandWord> words,
                          read_command_line(arguments, syntax));
            PruneRequest request;
            std::vector<std::string_view> files;
            for (const CommandWord& word : words)
            {
                if (word.flag.empty())
                {
                    files.push_back(word.text);
                    continue;
                }

                SA_TRY(set_option(word, request));
            }

            SA_FAIL_IF(files.size() != 2 || request.output.empty() || request.sparsity <= 0.0 ||
                           request.batches < 1,
                       StatusCode::InvalidDescription, "{}", K_PRUNE_USAGE_LINE);
            request.model = files[0];
            request.weights = files[1];
            return request;
        }

        Result<PruneReport> prune_model(const PruneRequest& request, const Registries& registries,
                                        ExecutionBackend& backend)
        {
            // The engine throws when it cannot allocate; the guard returns a status.
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Execute,
                [&]() -> Result<PruneReport> { return prune(request, registries, backend); });
        }
    } // namespace Apps
} // namespace SushiAI
