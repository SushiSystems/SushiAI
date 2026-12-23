/**************************************************************************/
/* class_targets.hpp                                                      */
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
 * @file class_targets.hpp
 * @brief Declares how a classification loss reads its [N, C] targets and scores against them.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/kept_rows.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/objective_output.hpp>

namespace SushiAI
{
    namespace Train
    {
        class ObjectiveLeaves;

        /** @brief Reads one kind of label into an [N, C] target and scores logits against it. */
        class ClassTargets
        {
            public:
                virtual ~ClassTargets() = default;

                /** @brief Requires and accepts the roles the targets are read from. */
                virtual void declare(ObjectiveLeaves& leaves, const ObjectiveTarget& target,
                                     std::int64_t classes) const = 0;

                /**
                 * @brief Writes the targets of @p batch into the [N, C] leaf @p targets.
                 * @return Success, or the failure that names what the batch lacks or misstates.
                 */
                [[nodiscard]] virtual Status fill(const Data::Batch& batch,
                                                  const ObjectiveTarget& target,
                                                  SushiBLAS::Tensor& targets) const = 0;

                /**
                 * @brief Adds the metrics of [N, C] @p logits against @p batch over @p kept rows.
                 * @param classes C, the columns of the logits.
                 */
                [[nodiscard]] virtual Status measure(const Data::Batch& batch,
                                                     const ObjectiveTarget& target,
                                                     SushiRuntime::span<const double> logits,
                                                     std::int64_t classes, const KeptRows& kept,
                                                     Metrics& metrics) const = 0;

                /** @brief Returns the names measure() adds. */
                [[nodiscard]] virtual SushiRuntime::span<const std::string_view> metric_names()
                    const noexcept = 0;
        };

        /** @brief Returns targets of 0 or 1 per class, `labels` [N, C], scored by macro F1. */
        [[nodiscard]] Result<std::unique_ptr<const ClassTargets>> make_multi_label_targets()
            noexcept;

        /** @brief Returns targets of a quality in [0, 1] per class, `quality_targets` [N, C]. */
        [[nodiscard]] Result<std::unique_ptr<const ClassTargets>> make_quality_targets() noexcept;

    } // namespace Train
} // namespace SushiAI
