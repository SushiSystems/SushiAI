/**************************************************************************/
/* augmix_jsd_objective.cpp                                               */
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
 * @file augmix_jsd_objective.cpp
 * @brief Implements the clean cross entropy, the group mean and the divergence.
 * @author Mustafa Garip
 */

#include <SushiAI/train/augmix_jsd_objective.hpp>

#include <string>
#include <utility>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/train/batch_role.hpp>
#include <SushiAI/train/dense_losses.hpp>
#include <SushiAI/train/host_values.hpp>
#include <SushiAI/train/metrics.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            constexpr std::int64_t K_GROUP = 3;

            constexpr double K_DEFAULT_WEIGHT = 12.0;

            /** @brief Bounds the logarithm of the mean, as the reference code does. */
            constexpr double K_MEAN_FLOOR = 1e-7;

            /** @brief Returns the int32 labels of @p batch, one per row, checked by group. */
            [[nodiscard]] Result<const std::int32_t*> read_labels(const Data::Batch& batch,
                                                                  std::string_view role,
                                                                  std::int64_t rows,
                                                                  std::int64_t classes) noexcept
            {
                SA_TRY_ASSIGN(const Data::BatchTarget* const labels,
                              require_batch_role(batch, role));
                SA_FAIL_IF(labels->values.dtype != DType::Int32 ||
                               labels->values.num_elements != rows,
                           StatusCode::Incompatible,
                           "augmix_jsd reads '{}' as {} int32 labels; the batch holds {} {}",
                           role, rows, labels->values.num_elements,
                           dtype_name(labels->values.dtype));

                const std::int32_t* const label = labels->values.data_as<std::int32_t>();
                for (std::int64_t row = 0; row < rows; ++row)
                {
                    SA_FAIL_IF(label[row] < 0 || label[row] >= classes ||
                                   label[row] != label[row - row % K_GROUP],
                               StatusCode::Incompatible,
                               "augmix_jsd: row {} holds label {}; rows come in threes of one "
                               "sample, from a repeated sampler with 3 copies",
                               row, label[row]);
                }
                return label;
            }
        } // namespace

        Result<std::unique_ptr<AugMixJsdObjective>> AugMixJsdObjective::make(
            std::int64_t batch, std::int64_t classes, double weight, DType dtype,
            ObjectiveSelection selection) noexcept
        {
            SA_FAIL_IF(batch < K_GROUP || batch % K_GROUP != 0 || classes < 2 || !(weight >= 0.0),
                       StatusCode::InvalidDescription,
                       "augmix_jsd needs a batch that is a multiple of 3, at least 2 classes and "
                       "a lambda of at least 0; it was given {}, {} and {}",
                       batch, classes, weight);
            SA_FAIL_IF(selection.mask.is_active(), StatusCode::InvalidDescription,
                       "augmix_jsd takes no type mask or sample weight");

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<AugMixJsdObjective>(new AugMixJsdObjective(
                    batch, classes, weight, dtype, std::move(selection)));
            });
        }

        void AugMixJsdObjective::declare(const Graph::GraphBuilder& builder,
                                         ObjectiveLeaves& leaves) const
        {
            leaves.add("targets", builder.input(Shape{batch_, classes_}, "targets", dtype_));
            leaves.add("group_mean",
                       builder.input(Shape{batch_, batch_}, "group_mean", dtype_));
            leaves.require(Data::TargetDescription{
                std::string(selection_.target.role_or(Data::K_ROLE_LABELS)), Shape{},
                DType::Int32, classes_});
        }

        Result<LossTrace> AugMixJsdObjective::loss(const Graph::GraphBuilder& builder,
                                                   const Graph::Graph& graph,
                                                   const NN::ModelOutputs& outputs,
                                                   const ObjectiveLeaves& leaves) const
        {
            SA_TRY_ASSIGN(const Graph::ValueID output, selection_.output.resolve(outputs));
            const Shape output_shape = graph.value(output).shape;
            const Shape expected{batch_, classes_};
            SA_FAIL_IF(output_shape != expected, StatusCode::InvalidDescription,
                       "The model produced {} but the loss needs {}", output_shape.to_string(),
                       expected.to_string());

            const Graph::Traced log_probs = builder.log_softmax(output);
            const Graph::Traced clean = builder.scale(
                emit_sum_of_elements(builder, graph,
                                     builder.mul(leaves.at("targets"), log_probs)),
                -1.0);

            // The sum of p (log p - log mean) over rows, over the rows, is the mean divergence.
            const Graph::Traced probs = builder.softmax(output);
            const Graph::Traced mean = builder.matmul(leaves.at("group_mean"), probs);
            const Graph::Traced log_mean = builder.log(
                builder.maximum(mean, builder.constant_like(mean, K_MEAN_FLOOR)));
            const Graph::Traced terms = builder.mul(probs, builder.sub(log_probs, log_mean));
            const Graph::Traced divergence =
                builder.scale(emit_sum_of_elements(builder, graph, terms),
                              weight_ / static_cast<double>(batch_));

            SA_TRY_ASSIGN(const Graph::ValueID loss, builder.add(clean, divergence));
            return LossTrace(loss);
        }

        Status AugMixJsdObjective::feed(const Data::Batch& batch, const ObjectiveLeaves& leaves,
                                        Graph::TensorPool& pool) const
        {
            SA_TRY_ASSIGN(const std::int32_t* const label,
                          read_labels(batch, selection_.target.role_or(Data::K_ROLE_LABELS),
                                      batch_, classes_));
            SA_TRY_ASSIGN(SushiBLAS::Tensor* const targets,
                          find_leaf_tensor(leaves, "targets", pool));
            SA_TRY_ASSIGN(SushiBLAS::Tensor* const means,
                          find_leaf_tensor(leaves, "group_mean", pool));

            SA_TRY_ASSIGN(const std::vector<double> one_hot,
                          SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                const std::int64_t groups = batch_ / K_GROUP;
                std::vector<double> values(static_cast<std::size_t>(batch_ * classes_), 0.0);
                for (std::int64_t row = 0; row < batch_; row += K_GROUP)
                {
                    values[static_cast<std::size_t>(row * classes_ + label[row])] =
                        1.0 / static_cast<double>(groups);
                }
                return values;
            }));
            SA_TRY_ASSIGN(const std::vector<double> groups,
                          SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<double> values(static_cast<std::size_t>(batch_ * batch_), 0.0);
                for (std::int64_t i = 0; i < batch_; ++i)
                {
                    for (std::int64_t j = i - i % K_GROUP; j < i - i % K_GROUP + K_GROUP; ++j)
                        values[static_cast<std::size_t>(i * batch_ + j)] = 1.0 / K_GROUP;
                }
                return values;
            }));

            SA_TRY(write_reals(*targets,
                               SushiRuntime::span<const double>(one_hot.data(), one_hot.size())));
            return write_reals(*means,
                               SushiRuntime::span<const double>(groups.data(), groups.size()));
        }

        Status AugMixJsdObjective::measure(const StepView& step, Metrics& metrics) const
        {
            SA_TRY_ASSIGN(const SushiBLAS::Tensor* const logits, selection_.output.resolve(step));
            SA_TRY_ASSIGN(const std::vector<double> scores,
                          read_host_reals(*logits, batch_ * classes_, "the logits"));
            SA_TRY_ASSIGN(const std::int32_t* const label,
                          read_labels(step.batch,
                                      selection_.target.role_or(Data::K_ROLE_LABELS), batch_,
                                      classes_));

            std::int64_t correct = 0;
            for (std::int64_t row = 0; row < batch_; row += K_GROUP)
            {
                std::int64_t best = 0;
                for (std::int64_t column = 1; column < classes_; ++column)
                {
                    if (scores[static_cast<std::size_t>(row * classes_ + column)] >
                        scores[static_cast<std::size_t>(row * classes_ + best)])
                        best = column;
                }
                correct += best == label[row] ? 1 : 0;
            }

            const double accuracy =
                static_cast<double>(correct) / static_cast<double>(batch_ / K_GROUP);
            return metrics.add(Metric{K_ACCURACY_METRIC, accuracy, true});
        }

        SushiRuntime::span<const std::string_view> AugMixJsdObjective::metric_names()
            const noexcept
        {
            static constexpr std::string_view K_NAMES[] = {K_ACCURACY_METRIC};
            return SushiRuntime::span<const std::string_view>(K_NAMES, 1);
        }

        Result<std::unique_ptr<Objective>> make_augmix_jsd(const ObjectiveContext& given,
                                                           const Config::Value& attributes,
                                                           std::string_view context) noexcept
        {
            SA_TRY_ASSIGN(ObjectiveSelection selection,
                          read_selection(attributes, context, "lambda"));
            double weight = K_DEFAULT_WEIGHT;
            if (attributes.has("lambda"))
            {
                const std::string where = Config::member_of(context, "lambda");
                SA_TRY_ASSIGN(const Config::Value& stated, attributes.at("lambda", where));
                SA_TRY_ASSIGN(weight, Config::read_real(stated, where));
            }

            SA_TRY_ASSIGN(std::unique_ptr<AugMixJsdObjective> made,
                          AugMixJsdObjective::make(given.batch, given.classes, weight,
                                                   DType::Float32, std::move(selection)));
            return std::unique_ptr<Objective>(std::move(made));
        }
    } // namespace Train
} // namespace SushiAI
