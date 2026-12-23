/**************************************************************************/
/* single_label_targets.cpp                                               */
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
 * @file single_label_targets.cpp
 * @brief Implements the targets of one class per sample, hard or soft.
 * @author Mustafa Garip
 */

#include <SushiAI/train/single_label_targets.hpp>

#include <cstddef>
#include <cstdint>
#include <string>

#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/batch_role.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/one_hot.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Returns the column of the largest of @p classes values from @p first. */
            [[nodiscard]] std::int64_t top_column(SushiRuntime::span<const double> logits,
                                                  std::size_t first,
                                                  std::int64_t classes) noexcept
            {
                std::int64_t best = 0;
                for (std::int64_t column = 1; column < classes; ++column)
                {
                    if (logits[first + static_cast<std::size_t>(column)]
                        > logits[first + static_cast<std::size_t>(best)])
                        best = column;
                }

                return best;
            }
        } // namespace

        void SingleLabelTargets::declare(ObjectiveLeaves& leaves, const ObjectiveTarget& target,
                                         std::int64_t classes) const
        {
            leaves.require(Data::TargetDescription{
                std::string(target.role_or(Data::K_ROLE_LABELS)), Shape{}, DType::Int32,
                classes});
            leaves.accept(Data::K_ROLE_SOFT_LABELS);
        }

        Status SingleLabelTargets::fill(const Data::Batch& batch, const ObjectiveTarget& target,
                                        SushiBLAS::Tensor& targets) const
        {
            SA_TRY_ASSIGN(const Data::BatchTarget* const labels,
                          require_batch_role(batch, target.role_or(Data::K_ROLE_LABELS)));

            // Mixed batches carry class weights beside the labels and replace their one-hot.
            const Data::BatchTarget* const soft =
                Data::find_target(batch.targets, Data::K_ROLE_SOFT_LABELS);
            if (soft != nullptr)
                return fill_soft_labels(soft->values, targets);

            return fill_one_hot(labels->values, targets);
        }

        Status SingleLabelTargets::measure(const Data::Batch& batch, const ObjectiveTarget& target,
                                           SushiRuntime::span<const double> logits,
                                           std::int64_t classes, const KeptRows& kept,
                                           Metrics& metrics) const
        {
            const std::string_view role = target.role_or(Data::K_ROLE_LABELS);
            SA_TRY_ASSIGN(const Data::BatchTarget* const labels, require_batch_role(batch, role));
            const std::int64_t rows = static_cast<std::int64_t>(logits.size()) / classes;
            SA_FAIL_IF(labels->values.dtype != DType::Int32
                       || labels->values.num_elements != rows,
                       StatusCode::Incompatible,
                       "Accuracy reads the role '{}' as {} {} values; the batch holds {} {}",
                       role, rows, dtype_name(DType::Int32), labels->values.num_elements,
                       dtype_name(labels->values.dtype));
            const std::int32_t* const label = labels->values.data_as<std::int32_t>();

            // A dropped row's label is a placeholder, so neither side of the fraction counts it.
            std::size_t correct = 0;
            std::size_t counted = 0;
            for (std::int64_t row = 0; row < rows; ++row)
            {
                if (!kept.keeps(row))
                    continue;

                ++counted;
                const std::size_t first = static_cast<std::size_t>(row * classes);
                if (top_column(logits, first, classes) == label[row])
                    ++correct;
            }

            const double accuracy = counted == 0
                ? 0.0 : static_cast<double>(correct) / static_cast<double>(counted);

            return metrics.add(Metric{K_ACCURACY_METRIC, accuracy, true});
        }

        SushiRuntime::span<const std::string_view> SingleLabelTargets::metric_names()
            const noexcept
        {
            static constexpr std::string_view K_NAMES[] = {K_ACCURACY_METRIC};

            return SushiRuntime::span<const std::string_view>(K_NAMES, 1);
        }

        Result<std::unique_ptr<const ClassTargets>> make_single_label_targets() noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, []()
            {
                return std::unique_ptr<const ClassTargets>(
                    std::make_unique<SingleLabelTargets>());
            });
        }

    } // namespace Train
} // namespace SushiAI
