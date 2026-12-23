/**************************************************************************/
/* class_targets.cpp                                                      */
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
 * @file class_targets.cpp
 * @brief Implements the multi-label and quality targets of a classification loss.
 * @author Mustafa Garip
 */

#include <SushiAI/train/class_targets.hpp>

#include <cmath>
#include <string>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/batch_role.hpp>
#include <SushiAI/train/binary_confusion.hpp>
#include <SushiAI/train/decision_threshold.hpp>
#include <SushiAI/train/dense_targets.hpp>
#include <SushiAI/train/host_values.hpp>
#include <SushiAI/train/objective.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Reads 0 or 1 per class. */
            class MultiLabelTargets final : public ClassTargets
            {
                public:
                    void declare(ObjectiveLeaves& leaves, const ObjectiveTarget& target,
                                 std::int64_t classes) const override
                    {
                        leaves.require(Data::TargetDescription{
                            std::string(target.role_or(Data::K_ROLE_LABELS)), Shape{classes},
                            DType::Float32, 0});
                    }

                    [[nodiscard]] Status fill(const Data::Batch& batch,
                                              const ObjectiveTarget& target,
                                              SushiBLAS::Tensor& targets) const override
                    {
                        SA_TRY_ASSIGN(const Data::BatchTarget* const labels,
                                      require_batch_role(
                                          batch, target.role_or(Data::K_ROLE_LABELS)));

                        return fill_binary_targets(labels->values, targets);
                    }

                    [[nodiscard]] Status measure(const Data::Batch& batch,
                                                 const ObjectiveTarget& target,
                                                 SushiRuntime::span<const double> logits,
                                                 std::int64_t classes, const KeptRows& kept,
                                                 Metrics& metrics) const override
                    {
                        SA_TRY_ASSIGN(const Data::BatchTarget* const labels,
                                      require_batch_role(
                                          batch, target.role_or(Data::K_ROLE_LABELS)));
                        SA_TRY_ASSIGN(const std::vector<double> truth,
                                      read_host_reals(
                                          labels->values,
                                          static_cast<std::int64_t>(logits.size()),
                                          "the labels"));

                        const std::int64_t rows =
                            static_cast<std::int64_t>(logits.size()) / classes;
                        const SushiRuntime::span<const double> read(truth.data(), truth.size());
                        double total = 0.0;
                        for (std::int64_t column = 0; column < classes; ++column)
                        {
                            total += f1_of(count_confusion(
                                logits, read, ColumnOfLogits{rows, classes, column},
                                logit_of(K_DEFAULT_THRESHOLD), kept));
                        }

                        return metrics.add(Metric{K_F1_METRIC,
                                                  total / static_cast<double>(classes), true});
                    }

                    [[nodiscard]] SushiRuntime::span<const std::string_view> metric_names()
                        const noexcept override
                    {
                        static constexpr std::string_view K_NAMES[] = {K_F1_METRIC};
                        return SushiRuntime::span<const std::string_view>(K_NAMES, 1);
                    }
            };

            /** @brief Reads a quality in [0, 1] per class, as a detector states its IoU. */
            class QualityTargets final : public ClassTargets
            {
                public:
                    void declare(ObjectiveLeaves& leaves, const ObjectiveTarget& target,
                                 std::int64_t classes) const override
                    {
                        leaves.require(Data::TargetDescription{
                            std::string(target.role_or(Data::K_ROLE_QUALITY_TARGETS)),
                            Shape{classes}, DType::Float32, 0});
                    }

                    [[nodiscard]] Status fill(const Data::Batch& batch,
                                              const ObjectiveTarget& target,
                                              SushiBLAS::Tensor& targets) const override
                    {
                        const std::string_view role =
                            target.role_or(Data::K_ROLE_QUALITY_TARGETS);
                        SA_TRY_ASSIGN(const Data::BatchTarget* const quality,
                                      require_batch_role(batch, role));
                        SA_TRY_ASSIGN(const std::vector<double> values,
                                      read_host_reals(quality->values, targets.num_elements,
                                                      role));
                        for (const double value : values)
                        {
                            SA_FAIL_IF(!(value >= 0.0 && value <= 1.0), StatusCode::Incompatible,
                                       "The role '{}' holds {}; a quality is in [0, 1]", role,
                                       value);
                        }

                        return write_reals(targets, SushiRuntime::span<const double>(
                                                        values.data(), values.size()));
                    }

                    [[nodiscard]] Status measure(const Data::Batch&, const ObjectiveTarget&,
                                                 SushiRuntime::span<const double>, std::int64_t,
                                                 const KeptRows&, Metrics&) const override
                    {
                        return Status();
                    }

                    [[nodiscard]] SushiRuntime::span<const std::string_view> metric_names()
                        const noexcept override
                    {
                        return SushiRuntime::span<const std::string_view>();
                    }
            };

            /** @brief Allocates one Targets behind the interface. */
            template <typename Targets>
            [[nodiscard]] Result<std::unique_ptr<const ClassTargets>> make_targets() noexcept
            {
                return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, []()
                {
                    return std::unique_ptr<const ClassTargets>(std::make_unique<Targets>());
                });
            }
        } // namespace

        Result<std::unique_ptr<const ClassTargets>> make_multi_label_targets() noexcept
        {
            return make_targets<MultiLabelTargets>();
        }

        Result<std::unique_ptr<const ClassTargets>> make_quality_targets() noexcept
        {
            return make_targets<QualityTargets>();
        }

    } // namespace Train
} // namespace SushiAI
