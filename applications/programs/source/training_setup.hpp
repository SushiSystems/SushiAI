/**************************************************************************/
/* training_setup.hpp                                                     */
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
 * @file training_setup.hpp
 * @brief Declares TrainingSetup, the model, data and training graph a training file builds.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/buffer_update_recorder.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/teacher.hpp>
#include <SushiAI/train/training_graph.hpp>

#include "graph_controls.hpp"
#include "registries.hpp"
#include "training_run.hpp"

namespace SushiAI
{
    namespace Train
    {
        class AveragedTeacher;
    } // namespace Train

    namespace Apps
    {
        /**
         * @enum SetupScope
         * @brief Names how much of the training graph a setup holds memory for.
         */
        enum class SetupScope : std::uint8_t
        {
            Step,    /**< Every value of the graph, planned, so the setup can run its step. */
            Results, /**< The state, a gradient per parameter, the loss and the update sources. */
        };

        /**
         * @brief Returns the batch the training graph is traced over.
         * @param rows The rows a replica is given, if any.
         * @param data_batch The batch size the data reads.
         * @return @p rows when given, otherwise @p data_batch.
         */
        [[nodiscard]] std::int64_t trace_batch(std::optional<std::int64_t> rows,
                                               std::int64_t data_batch) noexcept;

        /**
         * @brief Checks that the data supplies the sample shape the architecture declares.
         * @param model_file Names the architecture file in the refusal.
         * @param dataset Names the data in the refusal.
         * @return InvalidDescription naming both shapes when they differ.
         */
        [[nodiscard]] Status check_input_shape(std::string_view model_file, const Shape& declared,
                                               std::string_view dataset, const Shape& supplied);

        /**
         * @class TrainingSetup
         * @brief Holds what a training file builds on one engine before a run: the data, the
         *        model, the objective, the graph controls, the graph, the state and the pool.
         *
         * `sushiai train` builds one over the data's batch, a replica over its micro-batch,
         * the master of a cluster run one of SetupScope::Results. It holds no optimizer.
         */
        class TrainingSetup final
        {
            public:
                /**
                 * @brief Builds the setup the files describe on @p backend.
                 * @param backend Outlives the setup; its engine allocates the tensors.
                 * @param seed Seeds the random sites of the training trace.
                 * @param rows The rows of the traced batch; nothing takes the data's batch.
                 * @param freeze_epoch The epoch whose "freeze" rules the graph follows.
                 * @return The setup, or the first refusal of a factory, a trace or a bind.
                 */
                [[nodiscard]] static Result<std::unique_ptr<TrainingSetup>> make(
                    const Registries& registries, const Config::TrainSpec& spec,
                    const Config::ModelSpec& model_spec, ExecutionBackend& backend,
                    std::uint64_t seed, std::optional<std::int64_t> rows = std::nullopt,
                    SetupScope scope = SetupScope::Step, std::int64_t freeze_epoch = 0);

                TrainingSetup(const TrainingSetup&) = delete;
                TrainingSetup& operator=(const TrainingSetup&) = delete;
                TrainingSetup(TrainingSetup&&) = delete;
                TrainingSetup& operator=(TrainingSetup&&) = delete;
                ~TrainingSetup() = default;

                /** @brief Returns the batches of one epoch, read on the setup's engine. */
                [[nodiscard]] const Data::Dataset& dataset() const noexcept;

                /** @brief Returns the model the architecture file describes. */
                [[nodiscard]] const NN::ModelGraph& model() const noexcept;

                /** @brief Returns the model for a graph traced after the setup was made. */
                [[nodiscard]] NN::ModelGraph& model() noexcept;

                /** @brief Returns the element type the architecture file states for the input. */
                [[nodiscard]] DType input_dtype() const noexcept;

                /** @brief Returns what the objective was built from. */
                [[nodiscard]] const Train::ObjectiveContext& given() const noexcept;

                /** @brief Returns the objective the training graph was built with. */
                [[nodiscard]] const Train::Objective& objective() const noexcept;

                /** @brief Returns the training graph over the traced batch. */
                [[nodiscard]] const Train::TrainingGraph& built() const noexcept;

                /** @brief Returns what the file asks of the graph: precision, fusion, scaling. */
                [[nodiscard]] const GraphControls& controls() const noexcept;

                /** @brief Returns the parameters and buffers of the model. */
                [[nodiscard]] NN::ModelState& state() noexcept;

                /** @brief Returns the pool that holds the tensors of the training graph. */
                [[nodiscard]] Graph::TensorPool& pool() noexcept;

                /** @brief Returns each parameter with its gradient, in the order of the graph. */
                [[nodiscard]] const std::vector<Optim::ParameterSlot>& parameters()
                    const noexcept;

                /** @brief Returns the running-statistic updates of the training trace. */
                [[nodiscard]] const std::vector<Train::BufferUpdateSlot>& updates()
                    const noexcept;

                /**
                 * @brief Traces the model in Evaluation mode over @p batch_shape, with the
                 *        values the objective declares for its metrics.
                 * @param batch_shape The extents of the input leaf, batch first.
                 * @return A forward graph whose state leaves are those of state(), or the
                 *         failure of the model, the objective or a pass.
                 */
                [[nodiscard]] Result<Train::TracedStep> trace_evaluation(
                    const Shape& batch_shape);

                /**
                 * @brief Traces the training graph at @p sample_shape and binds it to the
                 *        state, the gradients and the loss scale of this setup.
                 * @param spec The file the setup was built from, its objective in @p objectives.
                 * @return The graph, or the first refusal of the factory, the trace or the bind;
                 *         a model whose parameters follow the input size is refused.
                 */
                [[nodiscard]] Result<SizedGraph> trace_size(
                    const Train::ObjectiveRegistry& objectives, const Config::TrainSpec& spec,
                    ExecutionBackend& backend, const Shape& sample_shape);

                /**
                 * @brief Traces the model in Evaluation mode over @p batch_shape, with no
                 *        value of the objective and no result only training reads.
                 * @param stage Computes what the graph publishes from the outputs of the model.
                 * @return A forward graph whose state leaves are those of state(), or the
                 *         failure of the model or a pass.
                 */
                [[nodiscard]] Result<Train::TracedStep> trace_inference(
                    const Shape& batch_shape, const Train::OutputStage& stage);

                /**
                 * @brief Traces the model in Evaluation mode and publishes every result of it, which
                 *        the roles of a teacher name.
                 * @return As trace_inference().
                 */
                [[nodiscard]] Result<Train::TracedStep> trace_teacher(const Shape& batch_shape);

                /**
                 * @brief Moves the running-statistic updates out, for a step to own.
                 * @return The updates; updates() is empty after the call.
                 */
                [[nodiscard]] std::vector<Train::BufferUpdateSlot> take_updates() noexcept;

                /**
                 * @brief Adds the roles of the file's "teacher" to the batches of @p dataset,
                 *        which it returns unchanged when the file has none.
                 */
                [[nodiscard]] Result<std::unique_ptr<Data::Dataset>> annotate_with_teacher(
                    std::unique_ptr<Data::Dataset> dataset);

                /** @brief Returns the averaged teacher awaiting its average, or null. */
                [[nodiscard]] Train::AveragedTeacher* averaged_teacher() noexcept;

            private:
                /** @brief Holds the parts read first; make() fills every other member. */
                TrainingSetup(std::unique_ptr<Data::Dataset> read_dataset,
                              NN::ModelGraph built_model, Train::ObjectiveContext context,
                              SushiBLAS::Engine& engine) noexcept;

                /// @brief The teacher of the file, shared by the training and validation data.
                std::shared_ptr<Train::Teacher> teacher_;

                /// @brief The same teacher when it is the averaged student, else null.
                Train::AveragedTeacher* averaged_teacher_ = nullptr;

                /// @brief Allocates the roles the teacher fills; null without one.
                SushiBLAS::Engine* engine_ = nullptr;

                /// @brief The batches of one epoch, read on the setup's engine.
                std::unique_ptr<Data::Dataset> dataset_;

                /// @brief The model the architecture file describes.
                NN::ModelGraph model_;

                /// @brief The element type of the input leaf, as the architecture file states it.
                DType input_dtype_ = DType::Float32;

                /// @brief The options the training graph was traced with; they view controls_.
                Train::GraphOptions graph_options_;

                /// @brief What the objective was built from.
                Train::ObjectiveContext given_;

                /// @brief The objective the training graph was built with.
                std::unique_ptr<Train::Objective> objective_;

                /// @brief What the file asks of the graph; the trace reads its policy and lists.
                std::unique_ptr<GraphControls> controls_;

                /// @brief The training graph over the traced batch.
                Train::TrainingGraph built_;

                /// @brief The parameters and buffers of the model, as the initialisers left them.
                std::unique_ptr<NN::ModelState> state_;

                /// @brief The pool that holds the tensors of the training graph.
                std::unique_ptr<Graph::TensorPool> pool_;

                /// @brief Each parameter with its gradient, in the order of the training graph.
                std::vector<Optim::ParameterSlot> parameters_;

                /// @brief The running-statistic updates of the training trace.
                std::vector<Train::BufferUpdateSlot> updates_;
        };

    } // namespace Apps
} // namespace SushiAI
