/**************************************************************************/
/* class_loss_objective.hpp                                               */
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
 * @file class_loss_objective.hpp
 * @brief Declares the objective that any per-class loss over [N, C] logits plugs into.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/batch_fed.hpp>
#include <SushiAI/train/class_targets.hpp>
#include <SushiAI/train/class_terms.hpp>
#include <SushiAI/train/class_vector.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_output.hpp>
#include <SushiAI/train/row_loss_source.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Holds what tells one classification objective from another. */
        struct ClassLossParts
        {
            std::unique_ptr<const ClassTerms> terms;     /**< The loss of every class. */
            std::unique_ptr<const ClassTargets> targets; /**< What the terms compare with. */
            ClassVector class_weights;                   /**< Multiplies each class's term. */
            ClassVector logit_offsets;                   /**< Added to each class's logit. */
        };

        /**
         * @brief Computes ClassTerms over [N, C] logits, weights them by class, then averages.
         *
         * A sample's loss is the sum or the mean of its terms, as the terms state, and the loss
         * is the mean over the samples; a row mask keeps and weights samples.
         */
        class ClassLossObjective final : public Objective, public RowLossSource, public BatchFed
        {
            public:
                /**
                 * @brief Builds the objective of @p parts over @p batch samples of @p classes.
                 * @param type The name the objective reports; it outlives the objective.
                 * @return The objective, or InvalidDescription for extents below 1, another
                 *         element type than float32 or float64, or a vector of another length.
                 * @pre @p parts holds terms and targets.
                 */
                [[nodiscard]] static Result<std::unique_ptr<ClassLossObjective>> make(
                    std::string_view type, std::int64_t batch, std::int64_t classes,
                    ClassLossParts parts, ObjectiveSelection selection = {},
                    DType dtype = DType::Float32) noexcept;

                void declare(const Graph::GraphBuilder& builder,
                             ObjectiveLeaves& leaves) const override;

                [[nodiscard]] Result<LossTrace> loss(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const override;

                /** @brief Emits each sample's loss, for a hard example miner. */
                [[nodiscard]] Result<RowLosses> row_losses(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const override;

                [[nodiscard]] Status feed(const Data::Batch& batch, const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const override;

                [[nodiscard]] Status measure(const StepView& step,
                                             Metrics& metrics) const override;

                [[nodiscard]] SushiRuntime::span<const std::string_view> metric_names()
                    const noexcept override;

                std::string_view name() const noexcept override { return type_; }

            private:
                /** @brief Stores what make() has checked. */
                ClassLossObjective(std::string_view type, std::int64_t batch,
                                   std::int64_t classes, ClassLossParts parts,
                                   ObjectiveSelection selection, DType dtype) noexcept;

                /** @brief Emits the [N, C] terms, weighted by class, of the model's logits. */
                [[nodiscard]] Graph::Traced emit_terms(const Graph::GraphBuilder& builder,
                                                       const Graph::Graph& graph,
                                                       const NN::ModelOutputs& outputs,
                                                       const ObjectiveLeaves& leaves) const;

                /** @brief Returns what a row's sum of terms is multiplied by. */
                [[nodiscard]] double row_scale() const noexcept;

                /// @brief The name the objective reports.
                std::string_view type_;

                /// @brief N, the samples of a batch.
                std::int64_t batch_ = 0;

                /// @brief C, the classes.
                std::int64_t classes_ = 0;

                /// @brief The terms, the targets and the class vectors.
                ClassLossParts parts_;

                /// @brief The output it reads and the rows it keeps.
                ObjectiveSelection selection_;

                /// @brief The element type of the leaves.
                DType dtype_ = DType::Float32;
        };

    } // namespace Train
} // namespace SushiAI
