/**************************************************************************/
/* distillation_objective.hpp                                             */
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
 * @file distillation_objective.hpp
 * @brief Declares the objective that pulls a model's class probabilities to a teacher's.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/batch_fed.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/train/objective_output.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the distillation objective of a training file. */
        inline constexpr std::string_view K_DISTILLATION_TYPE = "distillation";

        /** @brief Names the metric of the rows whose best class is the teacher's. */
        inline constexpr std::string_view K_TEACHER_AGREEMENT_METRIC = "teacher_agreement";

        /** @brief Names the divergence between the teacher's and the student's probabilities. */
        enum class Divergence : std::uint8_t
        {
            ForwardKl, /**< KL(teacher || student), "forward_kl" (Hinton et al.). */
            ReverseKl, /**< KL(student || teacher), "reverse_kl". */
            Gjs,       /**< Generalised Jensen-Shannon, "gjs". */
        };

        /** @brief Holds the numbers of a distillation loss. */
        struct DistillationSettings
        {
            Divergence divergence = Divergence::ForwardKl; /**< Which divergence. */
            double temperature = 2.0; /**< Divides both logits; the loss is scaled by its square. */
            double teacher_share = 0.5; /**< The teacher's weight in the GJS mixture, "pi". */
        };

        /**
         * @brief Minimises the divergence of [N, C] logits from the role "teacher_logits",
         *        which a data file or the "teacher" of a training file fills.
         *
         * A hard-label term is added with a "sum" objective.
         */
        class DistillationObjective final : public Objective, public BatchFed
        {
            public:
                /**
                 * @brief Builds the objective over @p batch rows of @p classes logits.
                 * @return It, or InvalidDescription for a temperature that is not positive or a
                 *         share outside (0, 1).
                 */
                [[nodiscard]] static Result<std::unique_ptr<DistillationObjective>> make(
                    std::int64_t batch, std::int64_t classes, ObjectiveSelection selection,
                    const DistillationSettings& settings) noexcept;

                void declare(const Graph::GraphBuilder& builder,
                             ObjectiveLeaves& leaves) const override;

                [[nodiscard]] Result<LossTrace> loss(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const override;

                [[nodiscard]] Status feed(const Data::Batch& batch, const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const override;

                /** @brief Appends "teacher_agreement". */
                [[nodiscard]] Status measure(const StepView& step,
                                             Metrics& metrics) const override;

                [[nodiscard]] SushiRuntime::span<const std::string_view> metric_names()
                    const noexcept override;

                std::string_view name() const noexcept override { return K_DISTILLATION_TYPE; }

            private:
                /** @brief Stores values make() has checked. */
                DistillationObjective(std::int64_t batch, std::int64_t classes,
                                      ObjectiveSelection selection,
                                      const DistillationSettings& settings) noexcept;

                /// @brief Holds the rows of a batch.
                std::int64_t batch_;

                /// @brief Holds the logits of a row.
                std::int64_t classes_;

                /// @brief Holds the output and the role read.
                ObjectiveSelection selection_;

                /// @brief Holds the numbers of the loss.
                DistillationSettings settings_;
        };

        /**
         * @brief Builds the objective from "output", "target" (a role, "teacher_logits"),
         *        "loss" ("forward_kl", "reverse_kl" or "gjs"), "temperature" and "pi".
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_distillation(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

    } // namespace Train
} // namespace SushiAI
