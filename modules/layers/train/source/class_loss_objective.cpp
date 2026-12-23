/**************************************************************************/
/* class_loss_objective.cpp                                               */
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
 * @file class_loss_objective.cpp
 * @brief Implements the objective that any per-class loss over [N, C] logits plugs into.
 * @author Mustafa Garip
 */

#include <SushiAI/train/class_loss_objective.hpp>

#include <string>
#include <utility>
#include <vector>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/dense_losses.hpp>
#include <SushiAI/train/host_values.hpp>
#include <SushiAI/train/kept_rows.hpp>

#include "dense_objective.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Names the leaf of the values added to each class's logit. */
            constexpr std::string_view K_LOGIT_OFFSETS_LEAF = "logit_offsets";

            /** @brief Returns whether @p vector is absent or holds @p classes values. */
            [[nodiscard]] bool fits(const ClassVector& vector, std::int64_t classes) noexcept
            {
                return !vector.is_present()
                    || static_cast<std::int64_t>(vector.values().size()) == classes;
            }
        } // namespace

        Result<std::unique_ptr<ClassLossObjective>> ClassLossObjective::make(
            std::string_view type, std::int64_t batch, std::int64_t classes,
            ClassLossParts parts, ObjectiveSelection selection, DType dtype) noexcept
        {
            SA_FATAL_IF(parts.terms == nullptr || parts.targets == nullptr,
                        "A {} objective needs terms and targets", type);
            SA_TRY(Detail::validate_dense_leaf(batch, classes, dtype, type));
            SA_FAIL_IF(!fits(parts.class_weights, classes) || !fits(parts.logit_offsets, classes),
                       StatusCode::InvalidDescription,
                       "A {} objective over {} classes takes class vectors of that length", type,
                       classes);

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<ClassLossObjective>(new ClassLossObjective(
                    type, batch, classes, std::move(parts), std::move(selection), dtype));
            });
        }

        ClassLossObjective::ClassLossObjective(std::string_view type, std::int64_t batch,
                                               std::int64_t classes, ClassLossParts parts,
                                               ObjectiveSelection selection,
                                               DType dtype) noexcept
            : type_(type), batch_(batch), classes_(classes), parts_(std::move(parts)),
              selection_(std::move(selection)), dtype_(dtype)
        {

        }

        void ClassLossObjective::declare(const Graph::GraphBuilder& builder,
                                         ObjectiveLeaves& leaves) const
        {
            const Shape shape{batch_, classes_};
            leaves.add(Detail::K_TARGETS_LEAF,
                       builder.input(shape, Detail::K_TARGETS_LEAF, dtype_));
            parts_.targets->declare(leaves, selection_.target, classes_);
            selection_.mask.declare(builder, leaves, shape, dtype_);
            parts_.class_weights.declare(builder, leaves, K_CLASS_WEIGHTS_KEY, dtype_);
            parts_.logit_offsets.declare(builder, leaves, K_LOGIT_OFFSETS_LEAF, dtype_);
        }

        Graph::Traced ClassLossObjective::emit_terms(const Graph::GraphBuilder& builder,
                                                     const Graph::Graph& graph,
                                                     const NN::ModelOutputs& outputs,
                                                     const ObjectiveLeaves& leaves) const
        {
            Graph::ValueID logits = Detail::require_matrix_output(
                graph, outputs, Shape{batch_, classes_}, type_, selection_.output);
            if (parts_.logit_offsets.is_present())
            {
                SA_TRY_ASSIGN(logits, builder.broadcast_add(logits,
                                                            leaves.at(K_LOGIT_OFFSETS_LEAF),
                                                            Graph::BroadcastSide::Trailing));
            }

            Graph::Traced terms = parts_.terms->emit(builder, graph, logits,
                                                     leaves.at(Detail::K_TARGETS_LEAF));
            if (parts_.class_weights.is_present())
            {
                terms = builder.broadcast_mul(terms, leaves.at(K_CLASS_WEIGHTS_KEY),
                                              Graph::BroadcastSide::Trailing);
            }

            return terms;
        }

        double ClassLossObjective::row_scale() const noexcept
        {
            return parts_.terms->averages_classes() ? 1.0 / static_cast<double>(classes_) : 1.0;
        }

        Result<RowLosses> ClassLossObjective::row_losses(
            const Graph::GraphBuilder& builder, const Graph::Graph& graph,
            const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const
        {
            RowLosses rows;
            SA_TRY_ASSIGN(rows.values,
                          builder.scale(builder.sum_along(
                                            emit_terms(builder, graph, outputs, leaves),
                                            Shape{batch_}, Graph::BroadcastSide::Leading),
                                        row_scale()));
            if (selection_.mask.is_active())
            {
                SA_TRY_ASSIGN(rows.weights,
                              builder.sum_along(leaves.at(K_TYPE_MASK_WEIGHTS_LEAF),
                                                Shape{batch_}, Graph::BroadcastSide::Leading));
            }

            return rows;
        }

        Result<LossTrace> ClassLossObjective::loss(
            const Graph::GraphBuilder& builder, const Graph::Graph& graph,
            const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const
        {
            const Graph::Traced terms = emit_terms(builder, graph, outputs, leaves);
            if (selection_.mask.is_active())
            {
                SA_TRY_ASSIGN(const Graph::ValueID masked,
                              selection_.mask.emit_weighted(builder, graph, terms, leaves,
                                                            row_scale()));
                return LossTrace(masked);
            }

            SA_TRY_ASSIGN(const Graph::ValueID mean,
                          builder.scale(emit_sum_of_elements(builder, graph, terms),
                                        row_scale() / static_cast<double>(batch_)));
            return LossTrace(mean);
        }

        Status ClassLossObjective::feed(const Data::Batch& batch, const ObjectiveLeaves& leaves,
                                        Graph::TensorPool& pool) const
        {
            SA_TRY_ASSIGN(SushiBLAS::Tensor* const targets,
                          find_leaf_tensor(leaves, Detail::K_TARGETS_LEAF, pool));
            SA_TRY(parts_.targets->fill(batch, selection_.target, *targets));
            SA_TRY(parts_.class_weights.feed(leaves, K_CLASS_WEIGHTS_KEY, pool));
            SA_TRY(parts_.logit_offsets.feed(leaves, K_LOGIT_OFFSETS_LEAF, pool));

            return selection_.mask.feed(batch, leaves, pool);
        }

        Status ClassLossObjective::measure(const StepView& step, Metrics& metrics) const
        {
            // Targets that score nothing need no host copy of the logits.
            if (parts_.targets->metric_names().empty())
                return Status();

            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const logits, selection_.output.resolve(step));
            SA_TRY_ASSIGN(const std::vector<double> scores,
                          read_host_reals(*logits, batch_ * classes_, "the logits"));
            SA_TRY_ASSIGN(const KeptRows kept, selection_.mask.kept_rows_of(step.batch, batch_));

            return parts_.targets->measure(
                step.batch, selection_.target,
                SushiRuntime::span<const double>(scores.data(), scores.size()), classes_, kept,
                metrics);
        }

        SushiRuntime::span<const std::string_view> ClassLossObjective::metric_names()
            const noexcept
        {
            return parts_.targets->metric_names();
        }

    } // namespace Train
} // namespace SushiAI
