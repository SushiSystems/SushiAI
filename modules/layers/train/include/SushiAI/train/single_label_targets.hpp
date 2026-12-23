/**************************************************************************/
/* single_label_targets.hpp                                               */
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
 * @file single_label_targets.hpp
 * @brief Declares the targets of one class per sample, hard or soft.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>

#include <SushiAI/train/class_targets.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Reads `labels` [N], or `soft_labels` [N, C] when the batch holds them, and
         *        scores top-1 accuracy against the labels.
         */
        class SingleLabelTargets final : public ClassTargets
        {
            public:
                void declare(ObjectiveLeaves& leaves, const ObjectiveTarget& target,
                             std::int64_t classes) const override;

                [[nodiscard]] Status fill(const Data::Batch& batch, const ObjectiveTarget& target,
                                          SushiBLAS::Tensor& targets) const override;

                [[nodiscard]] Status measure(const Data::Batch& batch,
                                             const ObjectiveTarget& target,
                                             SushiRuntime::span<const double> logits,
                                             std::int64_t classes, const KeptRows& kept,
                                             Metrics& metrics) const override;

                [[nodiscard]] SushiRuntime::span<const std::string_view> metric_names()
                    const noexcept override;
        };

        /** @brief Returns SingleLabelTargets behind the ClassTargets interface. */
        [[nodiscard]] Result<std::unique_ptr<const ClassTargets>> make_single_label_targets()
            noexcept;

    } // namespace Train
} // namespace SushiAI
