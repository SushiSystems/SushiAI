/**************************************************************************/
/* objective.cpp                                                          */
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
 * @file objective.cpp
 * @brief Implements training objective functions.
 * @author Mustafa Garip
 */

#include <SushiAI/train/objective.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/nn/loss.hpp>
#include <SushiAI/train/host_values.hpp>
#include <SushiAI/train/dense_losses.hpp>
#include <SushiAI/train/kept_rows.hpp>

namespace SushiAI
{
    namespace Train
    {
        void ObjectiveLeaves::add(std::string_view role, Graph::ValueID id) noexcept
        {
            SA_FATAL_IF(has(role),
                        "the objective declared the leaf '{}' twice; each role names "
                        "one value", role);
            leaves_.emplace_back(std::string(role), id);
        }

        bool ObjectiveLeaves::has(std::string_view role) const noexcept
        {
            for (const std::pair<std::string, Graph::ValueID>& leaf : leaves_)
                if (leaf.first == role) return true;
            return false;
        }

        Graph::ValueID ObjectiveLeaves::at(std::string_view role) const noexcept
        {
            for (const std::pair<std::string, Graph::ValueID>& leaf : leaves_)
                if (leaf.first == role) return leaf.second;

            std::string declared;
            for (const std::pair<std::string, Graph::ValueID>& leaf : leaves_)
            {
                if (!declared.empty()) declared += ", ";
                declared += "'" + leaf.first + "'";
            }
            if (declared.empty()) declared = "(none)";

            SA_FATAL("the objective declared no leaf '{}'; it declared {}", role, declared);
        }

        void ObjectiveLeaves::require(Data::TargetDescription role) noexcept
        {
            required_.push_back(std::move(role));
        }

        void ObjectiveLeaves::accept(std::string_view role) noexcept
        {
            if (!accepts(role))
                accepted_.emplace_back(role);
        }

        bool ObjectiveLeaves::accepts(std::string_view role) const noexcept
        {
            for (const std::string& accepted : accepted_)
                if (accepted == role) return true;
            return false;
        }

        Result<SushiBLAS::Tensor*> find_leaf_tensor(const ObjectiveLeaves& leaves,
                                                    std::string_view role,
                                                    Graph::TensorPool& pool) noexcept
        {
            Graph::ValueID id = Graph::K_NO_VALUE;
            for (const std::pair<std::string, Graph::ValueID>& leaf : leaves.all())
            {
                if (leaf.first == role)
                    id = leaf.second;
            }

            SA_FAIL_IF(id == Graph::K_NO_VALUE, StatusCode::InvalidDescription,
                       "The objective declared no leaf '{}' in the leaves it was given", role);
            SA_FAIL_IF(!pool.is_bound(id), StatusCode::InvalidDescription,
                       "The pool holds no tensor for the objective's leaf '{}'", role);

            return &pool.tensor(id);
        }

        Result<NN::ModelOutputs> Objective::declare_metric_values(
            const Graph::GraphBuilder&, const NN::ModelOutputs&, const LossTrace&) const
        {
            return Result<NN::ModelOutputs>(NN::ModelOutputs());
        }

        Status Objective::feed(const Data::Batch& batch, const ObjectiveLeaves& leaves,
                               Graph::TensorPool& pool) const
        {
            const BatchFed* const fed = batch_fed();
            SA_FAIL_IF(fed == nullptr, StatusCode::Unsupported,
                       "The objective '{}' is fed by its own step, which computes its "
                       "targets between two runs; no batch alone fills them",
                       name());

            return fed->feed(batch, leaves, pool);
        }

        const BatchFed* Objective::batch_fed() const noexcept
        {
            return dynamic_cast<const BatchFed*>(this);
        }

        Status Objective::measure(const StepView&, Metrics&) const
        {
            return Status();
        }

        SushiRuntime::span<const std::string_view> Objective::metric_names() const noexcept
        {
            return SushiRuntime::span<const std::string_view>();
        }

        void CrossEntropyObjective::declare(const Graph::GraphBuilder& builder,
                                            ObjectiveLeaves& leaves) const
        {
            // Leaf matches the expected targets shape and element type.
            leaves.add("targets", builder.input(Shape{batch_, classes_}, "targets", dtype_));
            targets_.declare(leaves, selection_.target, classes_);
            selection_.mask.declare(builder, leaves, Shape{batch_, classes_}, dtype_);
            class_weights_.declare(builder, leaves, K_CLASS_WEIGHTS_KEY, dtype_);
        }

        Result<CrossEntropyObjective::LossInputs> CrossEntropyObjective::emit_inputs(
            const Graph::GraphBuilder& builder, const Graph::Graph& graph,
            const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const
        {
            // Cross-entropy reads one output: the named one, or the only one.
            SA_TRY_ASSIGN(const Graph::ValueID output, selection_.output.resolve(outputs));

            // By value: every emission below can reallocate the value vector.
            const Shape output_shape = graph.value(output).shape;
            const Shape expected_shape{batch_, classes_};
            SA_FAIL_IF(output_shape != expected_shape, StatusCode::InvalidDescription,
                       "The model produced {} but the loss needs {}", output_shape.to_string(),
                       expected_shape.to_string());

            Graph::ValueID targets = leaves.at("targets");
            if (label_smoothing_ > 0.0)
            {
                // (1 - e) y + e / C, so every class keeps a share of each target.
                const Graph::Traced share = builder.constant_like(
                    targets, label_smoothing_ / static_cast<double>(classes_));
                SA_TRY_ASSIGN(targets, builder.add(
                                           builder.scale(targets, 1.0 - label_smoothing_), share));
            }

            return LossInputs{output, targets};
        }

        Graph::Traced CrossEntropyObjective::emit_terms(const Graph::GraphBuilder& builder,
                                                        const LossInputs& inputs,
                                                        const ObjectiveLeaves& leaves)
            const noexcept
        {
            // The terms are t * log_softmax(x); a row's cross entropy is minus their row sum.
            const Graph::Traced terms =
                builder.mul(inputs.targets, builder.log_softmax(inputs.logits));
            if (!class_weights_.is_present())
                return terms;

            return builder.broadcast_mul(terms, leaves.at(K_CLASS_WEIGHTS_KEY),
                                         Graph::BroadcastSide::Trailing);
        }

        Result<RowLosses> CrossEntropyObjective::row_losses(
            const Graph::GraphBuilder& builder, const Graph::Graph& graph,
            const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const
        {
            SA_TRY_ASSIGN(const LossInputs inputs,
                          emit_inputs(builder, graph, outputs, leaves));
            RowLosses rows;
            SA_TRY_ASSIGN(rows.values,
                          builder.scale(builder.sum_along(emit_terms(builder, inputs, leaves),
                                                          Shape{batch_},
                                                          Graph::BroadcastSide::Leading),
                                        -1.0));
            if (selection_.mask.is_active())
            {
                SA_TRY_ASSIGN(rows.weights,
                              builder.sum_along(leaves.at(K_TYPE_MASK_WEIGHTS_LEAF),
                                                Shape{batch_}, Graph::BroadcastSide::Leading));
            }

            return rows;
        }

        Result<LossTrace> CrossEntropyObjective::loss(
            const Graph::GraphBuilder& builder, const Graph::Graph& graph,
            const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const
        {
            SA_TRY_ASSIGN(const LossInputs inputs,
                          emit_inputs(builder, graph, outputs, leaves));
            if (!selection_.mask.is_active() && !class_weights_.is_present())
            {
                SA_TRY_ASSIGN(const Graph::ValueID loss,
                              NN::CrossEntropyLoss{}.forward(builder, inputs.logits,
                                                             inputs.targets));
                return LossTrace(loss);
            }

            const Graph::Traced terms = emit_terms(builder, inputs, leaves);
            if (selection_.mask.is_active())
            {
                SA_TRY_ASSIGN(const Graph::ValueID masked,
                              selection_.mask.emit_weighted(builder, graph, terms, leaves, -1.0));
                return LossTrace(masked);
            }

            SA_TRY_ASSIGN(const Graph::ValueID mean,
                          builder.scale(emit_sum_of_elements(builder, graph, terms),
                                        -1.0 / static_cast<double>(batch_)));
            return LossTrace(mean);
        }

        Status CrossEntropyObjective::feed(const Data::Batch& batch,
                                           const ObjectiveLeaves& leaves,
                                           Graph::TensorPool& pool) const
        {
            SA_TRY_ASSIGN(SushiBLAS::Tensor* const targets,
                          find_leaf_tensor(leaves, "targets", pool));
            SA_TRY(targets_.fill(batch, selection_.target, *targets));
            SA_TRY(class_weights_.feed(leaves, K_CLASS_WEIGHTS_KEY, pool));

            return selection_.mask.feed(batch, leaves, pool);
        }

        Status CrossEntropyObjective::measure(const StepView& step, Metrics& metrics) const
        {
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const logits, selection_.output.resolve(step));
            SA_TRY_ASSIGN(const std::vector<double> scores,
                          read_host_reals(*logits, batch_ * classes_, "the logits"));
            SA_TRY_ASSIGN(const KeptRows kept, selection_.mask.kept_rows_of(step.batch, batch_));

            return targets_.measure(
                step.batch, selection_.target,
                SushiRuntime::span<const double>(scores.data(), scores.size()), classes_, kept,
                metrics);
        }

        SushiRuntime::span<const std::string_view> CrossEntropyObjective::metric_names()
            const noexcept
        {
            return targets_.metric_names();
        }

        Result<std::unique_ptr<Objective>> make_cross_entropy(const ObjectiveContext& given,
                                                              const Config::Value& attributes,
                                                              std::string_view context) noexcept
        {
            static constexpr std::string_view K_KEYS[] = {K_LABEL_SMOOTHING_KEY,
                                                          K_CLASS_WEIGHTS_KEY};
            SA_TRY_ASSIGN(ObjectiveSelection selection,
                          read_selection_with_keys(attributes, context, K_KEYS));

            double smoothing = 0.0;
            if (attributes.has(K_LABEL_SMOOTHING_KEY))
            {
                SA_TRY_ASSIGN(const Config::Value& stated,
                              attributes.at(K_LABEL_SMOOTHING_KEY, context));
                SA_TRY_ASSIGN(smoothing, stated.as_real(context));
                SA_FAIL_IF(!(smoothing >= 0.0 && smoothing < 1.0),
                           StatusCode::InvalidDescription,
                           "{}: '{}' is in [0, 1); got {}", context, K_LABEL_SMOOTHING_KEY,
                           smoothing);
            }

            // Data that states no class count leaves the classes to the width of the output.
            std::int64_t classes = given.classes;
            if (selection.output.is_named())
            {
                SA_TRY_ASSIGN(const OutputShape* const port,
                              selection.output.resolve(given, context));
                if (classes < 1 && port->shape.rank() == 2)
                    classes = port->shape[1];
            }

            SA_FAIL_IF(given.batch < 1 || classes < 1, StatusCode::InvalidDescription,
                       "{} needs a batch and a class count of at least 1; the data gives a "
                       "batch of {} and {} classes",
                       context, given.batch, classes);
            SA_TRY_ASSIGN(ClassVector weights,
                          read_class_weights(attributes, classes, context));

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<Objective>(std::make_unique<CrossEntropyObjective>(
                    given.batch, classes, DType::Float32, std::move(selection),
                    std::move(weights), smoothing));
            });
        }

    } // namespace Train
} // namespace SushiAI
