/**************************************************************************/
/* distillation_objective.cpp                                             */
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
 * @file distillation_objective.cpp
 * @brief Implements the distillation divergences and the teacher agreement metric.
 * @author Mustafa Garip
 */

#include <SushiAI/train/distillation_objective.hpp>

#include <string>
#include <utility>
#include <vector>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/graph/traced.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/train/batch_role.hpp>
#include <SushiAI/train/dense_losses.hpp>
#include <SushiAI/train/dense_targets.hpp>
#include <SushiAI/train/host_values.hpp>
#include <SushiAI/train/metrics.hpp>

#include "dense_objective.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            constexpr std::string_view K_LOSS_KEY = "loss";

            constexpr std::string_view K_TEMPERATURE_KEY = "temperature";

            constexpr std::string_view K_SHARE_KEY = "pi";

            constexpr std::string_view K_KEYS[] = {K_LOSS_KEY, K_TEMPERATURE_KEY, K_SHARE_KEY};

            /** @brief Keeps the logarithm of a mixture finite where both probabilities are 0. */
            constexpr double K_MIXTURE_FLOOR = 1e-20;

            /** @brief Returns Σ p (log p - log q) over every element. */
            [[nodiscard]] Graph::Traced emit_divergence(const Graph::GraphBuilder& builder,
                                                        Graph::Traced log_p,
                                                        Graph::Traced log_q) noexcept
            {
                return emit_sum_of_elements(
                    builder, builder.graph(),
                    builder.mul(builder.exp(log_p), builder.sub(log_p, log_q)));
            }

            /** @brief Reads "loss", "forward_kl" unless stated. */
            [[nodiscard]] Status read_divergence(const Config::Value& attributes,
                                                 std::string_view context,
                                                 Divergence& divergence) noexcept
            {
                if (!attributes.has(std::string(K_LOSS_KEY)))
                    return Status();

                const std::string where = Config::member_of(context, K_LOSS_KEY);
                SA_TRY_ASSIGN(const Config::Value& stated,
                              attributes.at(std::string(K_LOSS_KEY), where));
                SA_TRY_ASSIGN(const std::string* const name, Config::read_string(stated, where));
                SA_FAIL_IF(*name != "forward_kl" && *name != "reverse_kl" && *name != "gjs",
                           StatusCode::InvalidDescription,
                           "{} is 'forward_kl', 'reverse_kl' or 'gjs'; got '{}'", where, *name);
                divergence = *name == "gjs" ? Divergence::Gjs
                           : *name == "reverse_kl" ? Divergence::ReverseKl
                                                   : Divergence::ForwardKl;
                return Status();
            }

            /** @brief Returns the column of the largest of @p count values at @p first. */
            [[nodiscard]] std::int64_t best_of(const std::vector<double>& values,
                                               std::int64_t first, std::int64_t count) noexcept
            {
                std::int64_t best = 0;
                for (std::int64_t i = 1; i < count; ++i)
                {
                    if (values[static_cast<std::size_t>(first + i)] >
                        values[static_cast<std::size_t>(first + best)])
                        best = i;
                }

                return best;
            }
        } // namespace

        Result<std::unique_ptr<DistillationObjective>> DistillationObjective::make(
            std::int64_t batch, std::int64_t classes, ObjectiveSelection selection,
            const DistillationSettings& settings) noexcept
        {
            SA_FAIL_IF(!(settings.temperature > 0.0), StatusCode::InvalidDescription,
                       "distillation: a temperature of {} is not positive",
                       settings.temperature);
            SA_FAIL_IF(!(settings.teacher_share > 0.0 && settings.teacher_share < 1.0),
                       StatusCode::InvalidDescription, "distillation: 'pi' {} is not in (0, 1)",
                       settings.teacher_share);

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<DistillationObjective>(new DistillationObjective(
                    batch, classes, std::move(selection), settings));
            });
        }

        DistillationObjective::DistillationObjective(
            std::int64_t batch, std::int64_t classes, ObjectiveSelection selection,
            const DistillationSettings& settings) noexcept
            : batch_(batch), classes_(classes), selection_(std::move(selection)),
              settings_(settings)
        {

        }

        void DistillationObjective::declare(const Graph::GraphBuilder& builder,
                                            ObjectiveLeaves& leaves) const
        {
            leaves.add(Detail::K_TARGETS_LEAF,
                       builder.input(Shape{batch_, classes_}, Detail::K_TARGETS_LEAF,
                                     DType::Float32));
            leaves.require(Data::TargetDescription{
                std::string(selection_.target.role_or(Data::K_ROLE_TEACHER_LOGITS)),
                Shape{classes_}, DType::Float32, 0});
        }

        Result<LossTrace> DistillationObjective::loss(
            const Graph::GraphBuilder& builder, const Graph::Graph& graph,
            const NN::ModelOutputs& outputs, const ObjectiveLeaves& leaves) const
        {
            const Graph::ValueID predicted = Detail::require_matrix_output(
                graph, outputs, Shape{batch_, classes_}, K_DISTILLATION_TYPE, selection_.output);
            const double inverse = 1.0 / settings_.temperature;
            const Graph::Traced student =
                builder.log_softmax(builder.scale(predicted, inverse));
            const Graph::Traced teacher = builder.log_softmax(builder.scale(
                builder.cast(leaves.at(Detail::K_TARGETS_LEAF), graph.value(predicted).dtype),
                inverse));

            Graph::Traced total;
            if (settings_.divergence == Divergence::ForwardKl)
                total = emit_divergence(builder, teacher, student);
            else if (settings_.divergence == Divergence::ReverseKl)
                total = emit_divergence(builder, student, teacher);
            else
            {
                const double share = settings_.teacher_share;
                const Graph::Traced mixture =
                    builder.add(builder.scale(builder.exp(teacher), share),
                                builder.scale(builder.exp(student), 1.0 - share));
                const Graph::Traced log_mixture = builder.log(builder.maximum(
                    mixture, builder.constant_like(mixture, K_MIXTURE_FLOOR)));
                total = builder.add(
                    builder.scale(emit_divergence(builder, teacher, log_mixture), share),
                    builder.scale(emit_divergence(builder, student, log_mixture), 1.0 - share));
            }

            // Hinton et al. scale by T^2, which keeps the gradient's size apart from T.
            SA_TRY_ASSIGN(const Graph::ValueID loss,
                          builder.scale(total, settings_.temperature * settings_.temperature /
                                                   static_cast<double>(batch_)));
            return LossTrace(loss);
        }

        Status DistillationObjective::feed(const Data::Batch& batch,
                                           const ObjectiveLeaves& leaves,
                                           Graph::TensorPool& pool) const
        {
            SA_TRY_ASSIGN(const Data::BatchTarget* const teacher,
                          require_batch_role(batch, selection_.target.role_or(
                                                        Data::K_ROLE_TEACHER_LOGITS)));
            SA_TRY_ASSIGN(SushiBLAS::Tensor* const targets,
                          find_leaf_tensor(leaves, Detail::K_TARGETS_LEAF, pool));
            return fill_dense_targets(teacher->values, *targets);
        }

        Status DistillationObjective::measure(const StepView& step, Metrics& metrics) const
        {
            const std::int64_t elements = batch_ * classes_;
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const predicted, selection_.output.resolve(step));
            SA_TRY_ASSIGN(const std::vector<double> student,
                          read_host_reals(*predicted, elements, "the outputs"));
            SA_TRY_ASSIGN(const Data::BatchTarget* const stated,
                          require_batch_role(step.batch, selection_.target.role_or(
                                                             Data::K_ROLE_TEACHER_LOGITS)));
            SA_TRY_ASSIGN(const std::vector<double> teacher,
                          read_host_reals(stated->values, elements, "the teacher's logits"));

            std::int64_t agreed = 0;
            for (std::int64_t row = 0; row < batch_; ++row)
                agreed += best_of(student, row * classes_, classes_) ==
                                  best_of(teacher, row * classes_, classes_)
                              ? 1
                              : 0;

            return metrics.add(Metric{K_TEACHER_AGREEMENT_METRIC,
                                      static_cast<double>(agreed) / static_cast<double>(batch_),
                                      true});
        }

        SushiRuntime::span<const std::string_view> DistillationObjective::metric_names()
            const noexcept
        {
            static constexpr std::string_view K_NAMES[] = {K_TEACHER_AGREEMENT_METRIC};
            return SushiRuntime::span<const std::string_view>(K_NAMES, 1);
        }

        Result<std::unique_ptr<Objective>> make_distillation(const ObjectiveContext& given,
                                                             const Config::Value& attributes,
                                                             std::string_view context) noexcept
        {
            SA_TRY_ASSIGN(ObjectiveSelection selection,
                          read_selection_with_keys(
                              attributes, context,
                              SushiRuntime::span<const std::string_view>(K_KEYS, 3)));
            SA_FAIL_IF(selection.mask.is_active(), StatusCode::InvalidDescription,
                       "{} takes no type mask or sample weight", context);
            DistillationSettings settings;
            SA_TRY(read_divergence(attributes, context, settings.divergence));
            SA_TRY(Config::SectionReader(attributes, context).read_optional(K_TEMPERATURE_KEY, settings.temperature));
            SA_FAIL_IF(attributes.has(std::string(K_SHARE_KEY)) &&
                           settings.divergence != Divergence::Gjs,
                       StatusCode::InvalidDescription, "{} 'pi' is read by 'gjs' alone", context);
            SA_TRY(Config::SectionReader(attributes, context).read_optional(K_SHARE_KEY, settings.teacher_share));

            SA_TRY_ASSIGN(const OutputShape* const port,
                          Detail::read_matrix_output(given, context, selection.output));
            SA_TRY_ASSIGN(std::unique_ptr<DistillationObjective> made,
                          DistillationObjective::make(port->shape[0], port->shape[1],
                                                      std::move(selection), settings));
            return std::unique_ptr<Objective>(std::move(made));
        }

    } // namespace Train
} // namespace SushiAI
