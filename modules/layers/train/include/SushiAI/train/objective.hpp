/**************************************************************************/
/* objective.hpp                                                          */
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
 * @file objective.hpp
 * @brief Defines training objectives and their metrics.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/train/class_vector.hpp>
#include <SushiAI/train/loss_trace.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/train/objective_output.hpp>
#include <SushiAI/train/row_loss_source.hpp>
#include <SushiAI/train/batch_fed.hpp>
#include <SushiAI/train/single_label_targets.hpp>
#include <SushiAI/train/step_view.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @class ObjectiveLeaves
         * @brief Holds the graph leaves an objective declared and the batch roles it reads.
         *
         * For cross-entropy that is one [N, C] target leaf, built from the labels role of
         * a batch; for a PINN it would be the collocation points.
         */
        class ObjectiveLeaves
        {
            public:
                /**
                 * @brief Records that @p role is @p id.
                 * @param role What the leaf is for, e.g. "targets".
                 * @param id The declared value.
                 * @pre @p role was not declared yet; has() tells. A second declaration
                 *      stops the process.
                 */
                void add(std::string_view role, Graph::ValueID id) noexcept;

                /**
                 * @brief Whether @p role was declared.
                 * @param role What the leaf is for.
                 * @return True when it was.
                 */
                bool has(std::string_view role) const noexcept;

                /**
                 * @brief The value declared for @p role.
                 * @param role What the leaf is for.
                 * @return Its value id.
                 * @pre @p role was declared; has() tells. An undeclared role stops the
                 *      process with a message that lists the declared ones.
                 */
                Graph::ValueID at(std::string_view role) const noexcept;

                /** @brief Every declared leaf, in declaration order. */
                const std::vector<std::pair<std::string, Graph::ValueID>>& all() const noexcept
                {
                    return leaves_;
                }

                /**
                 * @brief Records that the objective reads @p role from every batch.
                 * @param role The role, its per-sample shape and its element type; a role
                 *             may be required more than once, and each entry is matched.
                 */
                void require(Data::TargetDescription role) noexcept;

                /** @brief Returns every batch role the objective reads, in declaration order. */
                [[nodiscard]] const std::vector<Data::TargetDescription>& required() const noexcept
                {
                    return required_;
                }

                /**
                 * @brief Records that the objective reads @p role from a batch that holds it.
                 *
                 * A role that changes a loss, "soft_labels" or "sample_weight", must be
                 * accepted before data publishing it is matched.
                 */
                void accept(std::string_view role) noexcept;

                /** @brief Returns whether accept() named @p role. */
                [[nodiscard]] bool accepts(std::string_view role) const noexcept;

                /** @brief Returns every role accept() named, in declaration order. */
                [[nodiscard]] const std::vector<std::string>& accepted() const noexcept
                {
                    return accepted_;
                }

            private:
                /** @brief Holds every declared leaf with its role, in declaration order. */
                std::vector<std::pair<std::string, Graph::ValueID>> leaves_;

                /** @brief Holds every batch role the objective reads, in declaration order. */
                std::vector<Data::TargetDescription> required_;

                /** @brief Holds every role read only from a batch that has it. */
                std::vector<std::string> accepted_;
        };

        /**
         * @brief Returns the tensor @p pool holds for the leaf @p leaves declared as @p role.
         * @return The tensor, never null, or InvalidDescription when @p leaves declared no
         *         such role or @p pool holds no tensor for it.
         */
        [[nodiscard]] Result<SushiBLAS::Tensor*> find_leaf_tensor(const ObjectiveLeaves& leaves,
                                                                  std::string_view role,
                                                                  Graph::TensorPool& pool) noexcept;

        /**
         * @class Objective
         * @brief What a model is being trained to minimise.
         */
        class Objective
        {
            public:
                virtual ~Objective() = default;

                /**
                 * @brief Declares the leaves the graph needs beyond the model's input, and
                 *        the batch roles they are filled from.
                 * @param builder Where the leaves go.
                 * @param leaves Where to record them, by role.
                 */
                virtual void declare(const Graph::GraphBuilder& builder,
                                     ObjectiveLeaves& leaves) const = 0;

                /**
                 * @brief Computes the scalar loss from the model's named outputs.
                 * @param builder Where the nodes go.
                 * @param graph The graph, for checking shapes.
                 * @param outputs The model's outputs; the objective names the ones it reads.
                 * @return The loss value with the values kept for declare_metric_values(), or
                 *         InvalidDescription for an unread output.
                 */
                [[nodiscard]] virtual Result<LossTrace> loss(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const = 0;

                /**
                 * @brief Emits the graph values the metrics read, computed on the device.
                 * @param builder Where the nodes go.
                 * @param outputs The model's outputs.
                 * @param trace What loss() returned, or a default trace for an evaluation graph.
                 * @return The values by name, found by measure() in StepView::values; none by
                 *         default; or the failure of an emission.
                 */
                [[nodiscard]] virtual Result<NN::ModelOutputs> declare_metric_values(
                    const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
                    const LossTrace& trace) const;

                /**
                 * @brief Writes the leaves from @p batch through batch_fed().
                 * @return Success; Unsupported for an objective whose targets its own step
                 *         computes; or the refusal of a role or a value.
                 */
                [[nodiscard]] Status feed(const Data::Batch& batch, const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const;

                /** @brief Reports whether a batch alone fills the leaves. */
                [[nodiscard]] bool is_fed_by_batch() const noexcept
                {
                    return batch_fed() != nullptr;
                }

                /**
                 * @brief Returns this objective's batch feeding.
                 * @return This as a BatchFed, when it is one; null when its own step computes
                 *         its targets.
                 */
                [[nodiscard]] virtual const BatchFed* batch_fed() const noexcept;

                /**
                 * @brief Appends the named numbers of a step that has run to @p metrics.
                 * @param step The batch, the loss and the outputs the step left on the host.
                 * @return Success, having appended nothing by default, or the refusal of
                 *         an output or a role the metric reads.
                 */
                [[nodiscard]] virtual Status measure(const StepView& step,
                                                     Metrics& metrics) const;

                /**
                 * @brief Names the metrics measure() appends, before it runs, so a composite
                 *        computes a metric two terms share once.
                 * @return Every name measure() may append, in order, as views of literals that
                 *         outlive the objective. Empty, the default, means a composite always
                 *         measures it.
                 */
                [[nodiscard]] virtual SushiRuntime::span<const std::string_view> metric_names()
                    const noexcept;

                /** @brief A short name for a run report. */
                virtual std::string_view name() const noexcept = 0;
        };

        /** @brief Names the key of the share of each target spread over every class. */
        inline constexpr std::string_view K_LABEL_SMOOTHING_KEY = "label_smoothing";

        /**
         * @class CrossEntropyObjective
         * @brief Multi-class cross-entropy over one-hot targets, and accuracy.
         *
         * Emits @c nll_loss(log_softmax(output), targets); feed() writes the one-hot rows
         * from the labels role. A type mask averages over its kept rows alone. Label smoothing
         * trains against (1 - e) y + e / C, and a class weight multiplies its class's term.
         */
        class CrossEntropyObjective final : public Objective, public RowLossSource, public BatchFed
        {
            public:
                /**
                 * @brief Constructs the objective for @p batch samples of @p classes classes.
                 * @param dtype The element type the leaves carry.
                 * @param selection The output it reads and the rows it keeps.
                 * @param class_weights One weight per class, or none.
                 * @param label_smoothing The share e spread over the classes, in [0, 1).
                 */
                CrossEntropyObjective(int64_t batch, int64_t classes,
                                      DType dtype = DType::Float32,
                                      ObjectiveSelection selection = {},
                                      ClassVector class_weights = {},
                                      double label_smoothing = 0.0) noexcept
                    : batch_(batch), classes_(classes), dtype_(dtype),
                      selection_(std::move(selection)),
                      class_weights_(std::move(class_weights)), label_smoothing_(label_smoothing)
                {

                }

                void declare(const Graph::GraphBuilder& builder,
                             ObjectiveLeaves& leaves) const override;

                [[nodiscard]] Result<LossTrace> loss(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const override;

                /** @brief Emits each sample's cross entropy, for a hard example miner. */
                [[nodiscard]] Result<RowLosses> row_losses(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const override;

                /**
                 * @brief Writes the one-hot row of every label with fill_one_hot(), then the
                 *        mask weights.
                 */
                [[nodiscard]] Status feed(const Data::Batch& batch,
                                          const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const override;

                /**
                 * @brief Appends "accuracy": the fraction of rows whose label is the
                 *        largest logit.
                 * @return InvalidDescription for a step that publishes no selected output,
                 *         logits the host cannot read or a batch with no labels role;
                 *         Incompatible for another count of logits or labels.
                 */
                [[nodiscard]] Status measure(const StepView& step,
                                             Metrics& metrics) const override;

                /** @brief Returns K_ACCURACY_METRIC. */
                [[nodiscard]] SushiRuntime::span<const std::string_view> metric_names()
                    const noexcept override;

                std::string_view name() const noexcept override { return "cross_entropy"; }

                /** @brief Returns the output the objective reads and the rows it keeps. */
                [[nodiscard]] const ObjectiveSelection& selection() const noexcept
                {
                    return selection_;
                }

            private:
                /** @brief Holds the logits and the targets a step's loss reads. */
                struct LossInputs
                {
                    Graph::ValueID logits = Graph::K_NO_VALUE;  /**< [batch, classes]. */
                    Graph::ValueID targets = Graph::K_NO_VALUE; /**< Smoothed when asked for. */
                };

                /** @brief Resolves the output and smooths the targets. */
                [[nodiscard]] Result<LossInputs> emit_inputs(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const;

                /** @brief Emits the [batch, classes] terms t log p, weighted per class. */
                [[nodiscard]] Graph::Traced emit_terms(const Graph::GraphBuilder& builder,
                                                       const LossInputs& inputs,
                                                       const ObjectiveLeaves& leaves)
                    const noexcept;

                int64_t batch_ = 0;
                int64_t classes_ = 0;
                DType dtype_ = DType::Float32;
                ObjectiveSelection selection_;
                ClassVector class_weights_;
                double label_smoothing_ = 0.0;
                SingleLabelTargets targets_;
        };

        /**
         * @brief Builds a cross-entropy objective over the batch and classes of @p given.
         * @param attributes "label_smoothing", "class_weights" and the selection keys.
         * @param context What to call this objective in a diagnostic.
         * @return The objective, or InvalidDescription for a key read_selection() refuses,
         *         for an output the model does not publish, or for a batch or a class
         *         count below 1.
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_cross_entropy(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

    } // namespace Train
} // namespace SushiAI
