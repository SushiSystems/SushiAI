/**************************************************************************/
/* trainer.hpp                                                            */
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
 * @file trainer.hpp
 * @brief Drives model training loops and compiled execution plans.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/input.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/fusion_selector.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/memory_plan.hpp>
#include <SushiAI/graph/precision.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/sharpness_perturbation.hpp>
#include <SushiAI/train/batch_step.hpp>
#include <SushiAI/train/buffer_update_recorder.hpp>
#include <SushiAI/train/extra_inputs.hpp>
#include <SushiAI/train/feed.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/step_view.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/train/training_step.hpp>

namespace SushiAI
{
    namespace NN
    {
        class ModelState;
    } // namespace NN

    namespace Train
    {
        /**
         * @brief Plans memory and binds the state, the loss, the update sources and gradients.
         * @param backend Runs the fill of the zeroed gradients.
         * @param built The traced graph; its pinned values follow those of @p options.
         * @param state The state of the model @p built was traced from; it owns the parameters.
         * @param pool Holds no leaf of the graph yet; a plan it holds must leave them unpacked.
         * @return A slot per trainable parameter, or InvalidDescription for one with no gradient.
         */
        [[nodiscard]] Result<std::vector<Optim::ParameterSlot>> bind_parameters(
            ExecutionBackend& backend, const TrainingGraph& built, const NN::ModelState& state,
            Graph::TensorPool& pool, Graph::PlanOptions options = {}) noexcept;

        /**
         * @brief Binds the state's storage, a zeroed gradient per parameter, the loss and the
         *        sources of the buffer updates, and allocates no other value of the graph.
         * @param backend Runs the fill of the zeroed gradients.
         * @param pool Holds no plan and no leaf of the graph; each value gets its own tensor.
         * @return Slots as bind_parameters() returns them, or the same failures.
         * @see modules/layers/train/README.md
         */
        [[nodiscard]] Result<std::vector<Optim::ParameterSlot>> bind_step_results(
            ExecutionBackend& backend, const TrainingGraph& built, const NN::ModelState& state,
            Graph::TensorPool& pool) noexcept;

        /**
         * @brief Binds a graph of the model at another input size to the state, gradients and
         *        loss scale of @p primary, so one update applies both.
         * @param pool Holds no plan; it borrows @p primary_pool's activation and scratch
         *        arenas, so the two steps never run at once.
         * @param primary_pool Holds @p primary, bound by bind_parameters(); outlives @p pool.
         * @return InvalidDescription for a parameter @p primary holds at another shape.
         */
        [[nodiscard]] Status bind_shared_parameters(ExecutionBackend& backend,
                                                    const TrainingGraph& built,
                                                    const NN::ModelState& state,
                                                    Graph::TensorPool& pool,
                                                    const TrainingGraph& primary,
                                                    const Graph::TensorPool& primary_pool)
            noexcept;

        /**
         * @struct TrainerOptions
         * @brief How the loop behaves.
         */
        struct TrainerOptions
        {
            /** @brief How many passes over the dataset fit() makes. */
            int64_t epochs = 1;

            /** @brief Asks the objective for its metrics after every step, a host read each. */
            bool track_metrics = true;


            /** @brief Whether to fold the optimizer's update into the compiled step. */
            OptimizerPlacement optimizer_placement = OptimizerPlacement::InPlan;
            /**
             * @brief How many batches one update reads; above 1 a step sums its gradients and
             *        apply_update() applies their mean.
             */
            std::size_t accumulation_steps = 1;

            /**
             * @brief Records its work behind every update, a weight average for one; outlives
             *        the trainer. Null records nothing.
             */
            Graph::StepRecorder* after_update = nullptr;

            /** @brief Trains with SAM, two passes a step; unset runs one pass. */
            std::optional<Optim::SharpnessOptions> sharpness{};

            /**
             * @brief Specifies the fusion selector for device-specific kernel variants.
             */
            const Graph::FusionSelector* fusion_selector = nullptr;

            /**
             * @brief Precision policy used to validate operand types before lowering.
             */
            const Graph::PrecisionPolicy* precision = nullptr;
        };

        /**
         * @struct StepMetrics
         * @brief What one step produced.
         */
        struct StepMetrics
        {
            /** @brief The loss the step computed. */
            double loss = 0.0;

            /** @brief What the objective measured; empty when metric tracking is off. */
            Metrics metrics;
        };

        /**
         * @struct RunReport
         * @brief What a whole fit() produced.
         */
        struct RunReport
        {
            /** @brief How many times the step was compiled. One, or something is wrong. */
            std::size_t compile_count = 0;

            /** @brief How many steps ran. */
            std::size_t steps = 0;

            /**
             * @brief Total number of operations comprising the compiled step.
             */
            std::size_t operations_per_step = 0;

            /** @brief The first step's loss. */
            double first_loss = 0.0;

            /** @brief The last step's loss. */
            double last_loss = 0.0;

            /** @brief The last step's metrics; empty when metric tracking is off. */
            Metrics last_metrics;

            /** @brief A multi-line human-readable summary. */
            std::string to_string() const noexcept;
        };

        /**
         * @class Trainer
         * @brief Owns the training step and drives it over a dataset.
         */
        class Trainer final
        {
            public:
                /**
                 * @brief Lowers the graph of @p built, compiles the step and builds a trainer.
                 * @param backend Must outlive the trainer, as must @p pool and @p optimizer.
                 * @param built Its loss holds one float32 or float64 element.
                 * @param objective What @p built was built with; outlives the trainer.
                 * @return The trainer; InvalidDescription, also for accumulation_steps of 0 or
                 *         what MicroBatchStep::make() refuses; or the compilation's failure.
                 */
                [[nodiscard]] static Result<std::unique_ptr<Trainer>> make(
                    ExecutionBackend& backend, const TrainingGraph& built,
                    Graph::TensorPool& pool, const Objective& objective,
                    Optim::Optimizer& optimizer, TrainerOptions options = {},
                    std::vector<BufferUpdateSlot> updates = {}) noexcept;

                Trainer(const Trainer&) = delete;
                Trainer& operator=(const Trainer&) = delete;
                Trainer(Trainer&&) = delete;
                Trainer& operator=(Trainer&&) = delete;
                ~Trainer() = default;

                /**
                 * @brief Applies the update of the batches run since the last one.
                 * @return Success; InvalidDescription for a trainer whose every step updates,
                 *         or when no batch has run since the last update; or the failure of
                 *         the replay.
                 */
                [[nodiscard]] Status apply_update() noexcept;

                /**
                 * @brief Returns how many batches have run since the last update.
                 * @return Zero for a trainer whose every step updates.
                 */
                [[nodiscard]] std::size_t pending_batches() const noexcept
                {
                    return step_->pending();
                }

                /**
                 * @brief Runs one step: feed, replay, metrics, and the update of a trainer that
                 *        does not accumulate.
                 * @return The loss and the metrics of the step, the refusal of the feed() or
                 *         the measure() of the objective, InvalidDescription naming a leaf its
                 *         feed() left unwritten or an extra input the batch has no role for,
                 *         Incompatible for a @p batch of other shapes, or the run's failure.
                 */
                [[nodiscard]] Result<StepMetrics> run_step(const Data::Batch& batch) noexcept;

                /**
                 * @brief Runs the epochs over @p dataset, from @p first_epoch to options.epochs,
                 *        with an update every accumulation_steps batches and at an epoch's end.
                 * @param first_epoch In [0, options.epochs]; the dataset begins that epoch.
                 * @return The run's summary, InvalidDescription for an empty dataset or a first
                 *         epoch outside the run, Incompatible for another batch size, or the
                 *         failure of a match or of a step.
                 */
                [[nodiscard]] Result<RunReport> fit(const Data::Dataset& dataset,
                                                    int64_t first_epoch = 0) noexcept;

                /** @brief Returns how many times the step has been compiled. */
                [[nodiscard]] std::size_t compile_count() const noexcept
                {
                    return step_->step().compile_count();
                }

                /** @brief Returns how many steps have run. */
                [[nodiscard]] std::size_t step_count() const noexcept
                {
                    return steps_;
                }

                /** @brief Returns whether the optimizer's update is part of the compiled step. */
                [[nodiscard]] bool optimizer_is_in_plan() const noexcept
                {
                    return step_->optimizer_is_in_plan();
                }

                /** @brief Returns the compiled step. */
                [[nodiscard]] const Graph::CompiledStep& step() const noexcept
                {
                    return step_->step();
                }

                /**
                 * @brief Sets the run count of the compiled step to that of a saved run.
                 * @param count What step().run_count() of the saved run returned; step_count()
                 *              keeps counting the steps of this trainer.
                 * @return What Graph::CompiledStep::restore_run_count() returns.
                 */
                [[nodiscard]] Status restore_run_count(std::size_t count) noexcept
                {
                    return step_->restore_run_count(count);
                }

                /** @brief Copies the loss to the host; a failed copy stops the process. */
                [[nodiscard]] double current_loss() const noexcept;

                /** @brief Returns the options in force. */
                [[nodiscard]] TrainerOptions& options() noexcept
                {
                    return options_;
                }

            private:
                /** @brief Holds what the loop reads of a training graph. */
                struct Binding
                {
                    Graph::ValueID inputs = Graph::K_NO_VALUE; /**< The minibatch input leaf. */
                    Graph::ValueID loss = Graph::K_NO_VALUE;   /**< The 1-element loss. */
                    ObjectiveLeaves leaves;                    /**< Leaves the objective fills. */
                    NN::ModelOutputs outputs;                  /**< What the model published. */
                    NN::InputLeafList extra_inputs;            /**< Leaves the batch roles feed. */
                    NN::ModelOutputs metric_values;            /**< What the objective declared. */
                };

                /**
                 * @brief Checks @p binding, compiles the step and builds the trainer.
                 * @param objective Fills the leaves of @p binding; outlives the trainer.
                 * @return The trainer, or InvalidDescription, or the failure of the compilation.
                 */
                [[nodiscard]] static Result<std::unique_ptr<Trainer>> assemble(
                    ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
                    Binding binding, const Objective& objective, Optim::Optimizer& optimizer,
                    TrainerOptions options, std::vector<BufferUpdateSlot> updates);

                /**
                 * @brief Stores the parts assemble() checked and compiled.
                 * @param step The step whose every run updates, or null.
                 * @param accumulating The step that sums batches, set when @p step is null.
                 * @param rows The first extent of the inputs.
                 * @param outputs The tensor of every output the model published.
                 * @param values The tensor of every value the objective declared.
                 */
                Trainer(ExecutionBackend& backend, Graph::TensorPool& pool, Binding binding,
                        const Objective& objective, TrainerOptions options,
                        std::unique_ptr<BatchStep> step, int64_t rows,
                        const Data::InputDescription& input,
                        std::vector<StepOutput> outputs,
                        std::vector<StepOutput> values) noexcept;

                /// @brief The backend the batch copies are recorded and run on; not owned.
                ExecutionBackend* backend_;

                /// @brief The pool that holds the step's tensors; not owned.
                Graph::TensorPool* pool_;

                /// @brief The values the loop reads and the leaves the objective fills.
                Binding binding_;

                /// @brief The objective that feeds and measures every step; not owned.
                const Objective* objective_;

                /// @brief The options in force.
                TrainerOptions options_;

                /// @brief The step that replays a batch and applies the update; never null.
                std::unique_ptr<BatchStep> step_;

                /// @brief The number of samples per batch.
                int64_t rows_ = 0;

                /// @brief The input the step reads, matched against a dataset by fit().
                Data::InputDescription input_;

                /// @brief The tensor of every output the model published, read by measure().
                std::vector<StepOutput> outputs_;

                /// @brief The tensor of every value the objective declared, read by measure().
                std::vector<StepOutput> values_;

                /// @brief The feeds of the extra inputs of the step in hand, kept between steps.
                std::vector<NamedFeed> extra_feeds_;

                /// @brief The number of steps that have run.
                std::size_t steps_ = 0;
        };

    } // namespace Train
} // namespace SushiAI
