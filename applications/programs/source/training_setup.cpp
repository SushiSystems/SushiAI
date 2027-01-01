/**************************************************************************/
/* training_setup.cpp                                                     */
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
 * @file training_setup.cpp
 * @brief Implements TrainingSetup, which builds what a training file describes on one engine.
 * @author Mustafa Garip
 */

#include "training_setup.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/data_adapt.hpp>
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/embedding.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/train/adapter_rules.hpp>
#include <SushiAI/train/freeze_rules.hpp>
#include <SushiAI/train/objective_registry.hpp>
#include <SushiAI/train/role_match.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/teacher_dataset.hpp>
#include <SushiAI/train/trainer.hpp>

#include "quantization_setup.hpp"
#include "teacher_build.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Lists the roles whose description states the class count of a dataset. */
            constexpr std::string_view K_CLASS_ROLES[] = {Data::K_ROLE_LABELS,
                                                          Data::K_ROLE_CLASSES};

            /** @brief Returns the class count the first class role of @p dataset states, else 0. */
            [[nodiscard]] std::int64_t class_count_of(const Data::Dataset& dataset) noexcept
            {
                for (const std::string_view role : K_CLASS_ROLES)
                {
                    const Data::TargetDescription* const described =
                        Data::find_target(dataset.targets(), role);
                    if (described != nullptr)
                        return described->classes;
                }

                return 0;
            }

            /**
             * @brief Returns the rows of the first embedding of @p model, else 0.
             *
             * The nodes are in topological order, so the first embedding is the one a token id
             * reaches before any other; a model with no embedding has no ids to bound.
             */
            [[nodiscard]] std::int64_t input_rows_of(const NN::ModelGraph& model) noexcept
            {
                for (std::size_t index = 0; index < model.size(); ++index)
                {
                    const NN::Embedding* const embedding = NN::find_embedding(model.node(index));
                    if (embedding != nullptr)
                        return embedding->num_embeddings;
                }

                return 0;
            }

            /** @brief Attaches the adapters of the "adapters" block of @p spec, if it has one. */
            [[nodiscard]] Status attach_stated_adapters(NN::ModelGraph& model,
                                                        const Config::TrainSpec& spec)
            {
                if (spec.adapters.is_null())
                    return Status();

                SA_TRY_ASSIGN(const Train::AdapterPlan plan,
                              Train::read_adapter_plan(spec.adapters, "the adapters block"));
                return Train::attach_adapters(model, plan);
            }

            /**
             * @brief Freezes @p model as the "freeze" rules of @p spec state for @p epoch, then
             *        all but its adapters if it has any, and sets @p options to match.
             * @return InvalidDescription for a rule that names no parameter.
             */
            [[nodiscard]] Status freeze_model(NN::ModelGraph& model,
                                              const Config::TrainSpec& spec,
                                              std::int64_t epoch, Train::GraphOptions& options)
            {
                SA_TRY_ASSIGN(const std::vector<Train::FreezeRule> rules,
                              Train::read_freeze_rules(spec.freeze, "the freeze block"));

                // An adapter run changes no base statistic, or its merge would not reproduce it.
                options.keep_frozen_statistics =
                    spec.freeze_batchnorm || !spec.adapters.is_null();
                SA_TRY(Train::apply_freeze_rules(
                    model, SushiRuntime::span<const Train::FreezeRule>(rules.data(), rules.size()),
                    epoch));
                if (!spec.adapters.is_null())
                    Train::freeze_outside_adapters(model);

                return Status();
            }

        } // namespace

        std::int64_t trace_batch(std::optional<std::int64_t> rows,
                                 std::int64_t data_batch) noexcept
        {
            return rows ? *rows : data_batch;
        }

        Status check_input_shape(std::string_view model_file, const Shape& declared,
                                 std::string_view dataset, const Shape& supplied)
        {
            SA_FAIL_IF(supplied != declared, StatusCode::InvalidDescription,
                       "'{}' declares the input shape {}, but the '{}' data supplies {}",
                       model_file, declared.to_string(), dataset, supplied.to_string());
            return Status();
        }

        TrainingSetup::TrainingSetup(std::unique_ptr<Data::Dataset> read_dataset,
                                     NN::ModelGraph built_model, Train::ObjectiveContext context,
                                     SushiBLAS::Engine& engine) noexcept
            : dataset_(std::move(read_dataset)), model_(std::move(built_model)),
              given_(std::move(context)), pool_(std::make_unique<Graph::TensorPool>(engine))
        {

        }

        Result<std::unique_ptr<TrainingSetup>> TrainingSetup::make(
            const Registries& registries, const Config::TrainSpec& spec,
            const Config::ModelSpec& model_spec, ExecutionBackend& backend,
            std::uint64_t seed, std::optional<std::int64_t> rows, SetupScope scope,
            std::int64_t freeze_epoch)
        {
            SushiBLAS::Engine& engine = backend.engine();

            SA_TRY_ASSIGN(const Config::Value data_block,
                          Config::adapt_data_to_model(spec.data.attributes, model_spec,
                                                      spec.model_path.string()));
            SA_TRY_ASSIGN(std::unique_ptr<Data::Dataset> dataset,
                          Data::make_dataset(registries.datasets, engine, spec.data.type,
                                             data_block, "the data block"));

            const Shape sample_shape = dataset->sample_shape();
            SA_TRY(check_input_shape(spec.model_path.string(), model_spec.input_shape,
                                     dataset->name(), sample_shape));

            SA_TRY_ASSIGN(NN::ModelGraph model, NN::build_model(registries.nodes, model_spec));
            SA_TRY(attach_stated_adapters(model, spec));
            SA_TRY(attach_stated_quantization(model, spec));

            const std::int64_t batch_rows = trace_batch(rows, dataset->batch_size());
            SA_TRY_ASSIGN(const Shape batch_shape, Train::batch_shape(batch_rows, sample_shape));

            SA_TRY_ASSIGN(std::unique_ptr<GraphControls> controls, GraphControls::read(spec));

            // The probe trace states the published shapes an objective factory may read.
            Train::GraphOptions graph_options;
            graph_options.dtype = model_spec.input_dtype;
            graph_options.seed = seed;
            controls->apply(graph_options);
            SA_TRY_ASSIGN(const Train::TracedStep probe,
                          Train::build_probe_graph(model, batch_shape, graph_options));
            // The probe trace declared every parameter, so a rule can name one.
            SA_TRY(freeze_model(model, spec, freeze_epoch, graph_options));

            Train::ObjectiveContext given;
            given.batch = batch_rows;
            given.classes = class_count_of(*dataset);
            given.input_classes = input_rows_of(model);
            given.input_sample = sample_shape;
            given.task = model_spec.task;
            SA_TRY_ASSIGN(given.outputs, Train::list_output_shapes(probe.graph, probe.outputs));

            std::shared_ptr<Train::Teacher> teacher;
            Train::AveragedTeacher* averaged = nullptr;
            if (spec.teacher && spec.teacher->averaged)
            {
                SA_TRY_ASSIGN(const std::shared_ptr<Train::AveragedTeacher> made,
                              make_averaged_teacher(*spec.teacher, given.outputs));
                averaged = made.get();
                teacher = made;
            }
            else if (spec.teacher)
            {
                SA_TRY_ASSIGN(teacher, make_frozen_teacher(registries, *spec.teacher, backend,
                                                           batch_shape));
            }

            std::unique_ptr<TrainingSetup> setup(new TrainingSetup(
                nullptr, std::move(model), std::move(given), engine));
            setup->teacher_ = std::move(teacher);
            setup->averaged_teacher_ = averaged;
            setup->engine_ = &engine;
            SA_TRY_ASSIGN(setup->dataset_, setup->annotate_with_teacher(std::move(dataset)));

            // The options above view the controls, which keep their address through the move.
            setup->controls_ = std::move(controls);
            setup->input_dtype_ = model_spec.input_dtype;

            SA_TRY_ASSIGN(setup->objective_,
                          Train::make_objective(registries.objectives, spec.objective_type,
                                                setup->given_, spec.objective_attributes,
                                                "the objective block"));

            SA_TRY_ASSIGN(setup->built_,
                          Train::build_training_graph(setup->model_, *setup->objective_,
                                                      batch_shape, graph_options));
            SA_TRY(Train::match_roles(setup->built_.leaves, *setup->dataset_));

            setup->graph_options_ = graph_options;

            // The trace above declared every parameter and buffer the state lists.
            SA_TRY_ASSIGN(NN::ModelState state, NN::ModelState::create(engine, setup->model_));
            setup->state_ = std::make_unique<NN::ModelState>(std::move(state));

            if (scope == SetupScope::Step)
            {
                SA_TRY_ASSIGN(setup->parameters_,
                              Train::bind_parameters(backend, setup->built_, *setup->state_,
                                                     *setup->pool_));
            }
            else
            {
                SA_TRY_ASSIGN(setup->parameters_,
                              Train::bind_step_results(backend, setup->built_, *setup->state_,
                                                       *setup->pool_));
            }

            SA_TRY_ASSIGN(setup->updates_,
                          Train::bind_buffer_updates(setup->built_.updates, *setup->state_,
                                                     *setup->pool_));

            return Result<std::unique_ptr<TrainingSetup>>(std::move(setup));
        }

        const Data::Dataset& TrainingSetup::dataset() const noexcept
        {
            return *dataset_;
        }

        const NN::ModelGraph& TrainingSetup::model() const noexcept
        {
            return model_;
        }

        NN::ModelGraph& TrainingSetup::model() noexcept
        {
            return model_;
        }

        DType TrainingSetup::input_dtype() const noexcept
        {
            return input_dtype_;
        }

        const Train::ObjectiveContext& TrainingSetup::given() const noexcept
        {
            return given_;
        }

        const Train::Objective& TrainingSetup::objective() const noexcept
        {
            return *objective_;
        }

        const Train::TrainingGraph& TrainingSetup::built() const noexcept
        {
            return built_;
        }

        const GraphControls& TrainingSetup::controls() const noexcept
        {
            return *controls_;
        }

        NN::ModelState& TrainingSetup::state() noexcept
        {
            return *state_;
        }

        Graph::TensorPool& TrainingSetup::pool() noexcept
        {
            return *pool_;
        }

        const std::vector<Optim::ParameterSlot>& TrainingSetup::parameters() const noexcept
        {
            return parameters_;
        }

        const std::vector<Train::BufferUpdateSlot>& TrainingSetup::updates() const noexcept
        {
            return updates_;
        }

        Result<std::unique_ptr<Data::Dataset>> TrainingSetup::annotate_with_teacher(
            std::unique_ptr<Data::Dataset> dataset)
        {
            if (teacher_ == nullptr)
                return std::move(dataset);

            SA_TRY_ASSIGN(std::unique_ptr<Data::Dataset> annotated,
                          Train::TeacherDataset::make(*engine_, std::move(dataset), teacher_));
            return std::move(annotated);
        }

        Train::AveragedTeacher* TrainingSetup::averaged_teacher() noexcept
        {
            return averaged_teacher_;
        }

        Result<Train::TracedStep> TrainingSetup::trace_evaluation(const Shape& batch_shape)
        {
            Train::GraphOptions options;
            options.dtype = input_dtype_;

            return Train::build_evaluation_graph(model_, batch_shape, *objective_, options);
        }

        Result<Train::TracedStep> TrainingSetup::trace_inference(const Shape& batch_shape,
                                                                 const Train::OutputStage& stage)
        {
            Train::GraphOptions options;
            options.dtype = input_dtype_;
            options.omit_training_results = true;
            options.output_stage = &stage;

            return Train::build_evaluation_graph(model_, batch_shape, options);
        }

        Result<Train::TracedStep> TrainingSetup::trace_teacher(const Shape& batch_shape)
        {
            Train::GraphOptions options;
            options.dtype = input_dtype_;

            return Train::build_evaluation_graph(model_, batch_shape, options);
        }

        Result<SizedGraph> TrainingSetup::trace_size(const Train::ObjectiveRegistry& objectives,
                                                     const Config::TrainSpec& spec,
                                                     ExecutionBackend& backend,
                                                     const Shape& sample_shape)
        {
            SA_TRY_ASSIGN(const Shape batch_shape,
                          Train::batch_shape(given_.batch, sample_shape));
            Train::GraphOptions options = graph_options_;
            options.resized_input = true;
            SA_TRY_ASSIGN(const Train::TracedStep probe,
                          Train::build_probe_graph(model_, batch_shape, options));

            SizedGraph sized;
            sized.given = given_;
            sized.given.input_sample = sample_shape;
            SA_TRY_ASSIGN(sized.given.outputs,
                          Train::list_output_shapes(probe.graph, probe.outputs));
            SA_TRY_ASSIGN(sized.objective,
                          Train::make_objective(objectives, spec.objective_type, sized.given,
                                                spec.objective_attributes,
                                                "the objective block"));
            SA_TRY_ASSIGN(sized.built,
                          Train::build_training_graph(model_, *sized.objective, batch_shape,
                                                      options));
            SA_TRY(Train::match_roles(sized.built.leaves, *dataset_));

            sized.pool = std::make_unique<Graph::TensorPool>(backend.engine());
            SA_TRY(Train::bind_shared_parameters(backend, sized.built, *state_, *sized.pool,
                                                 built_, *pool_));
            SA_TRY_ASSIGN(sized.updates,
                          Train::bind_buffer_updates(sized.built.updates, *state_,
                                                     *sized.pool));

            return Result<SizedGraph>(std::move(sized));
        }

        std::vector<Train::BufferUpdateSlot> TrainingSetup::take_updates() noexcept
        {
            return std::move(updates_);
        }

    } // namespace Apps
} // namespace SushiAI
