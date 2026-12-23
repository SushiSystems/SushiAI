/**************************************************************************/
/* weighted_collator.hpp                                                  */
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
 * @file weighted_collator.hpp
 * @brief Declares the collator that adds each sample's loss weight to a task's roles.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/vision/datasets/collator.hpp>

namespace SushiAI::Vision::Datasets
{
    /** @brief Collates a task's roles, then "sample_weight" from FittedSample::weight. */
    class WeightedCollator final : public Collator
    {
        public:
            /**
             * @brief Wraps a task's collator.
             * @return It, or InvalidDescription for a null collator or one that already
             *         writes "sample_weight".
             */
            [[nodiscard]] static Result<std::unique_ptr<const Collator>> make(
                std::unique_ptr<const Collator> task) noexcept;

            [[nodiscard]] std::string_view task() const noexcept override
            {
                return inner_->task();
            }

            [[nodiscard]] const std::vector<Data::TargetDescription>& targets()
                const noexcept override
            {
                return targets_;
            }

            [[nodiscard]] bool reads_mask() const noexcept override
            {
                return inner_->reads_mask();
            }

            [[nodiscard]] Status collate(const SampleList& list,
                                         SushiRuntime::span<const FittedSample> samples,
                                         Data::Batch& batch) const override;

        private:
            /** @brief Stores what make() has checked. */
            WeightedCollator(std::unique_ptr<const Collator> task,
                             std::vector<Data::TargetDescription> targets) noexcept
                : inner_(std::move(task)), targets_(std::move(targets))
            {

            }

            /// @brief Holds the task's collator.
            std::unique_ptr<const Collator> inner_;

            /// @brief Holds the task's roles and "sample_weight".
            std::vector<Data::TargetDescription> targets_;
    };
} // namespace SushiAI::Vision::Datasets
