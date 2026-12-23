/**************************************************************************/
/* weighted_collator.cpp                                                  */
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
 * @file weighted_collator.cpp
 * @brief Implements the sample weight role beside a task's roles.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/datasets/weighted_collator.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/data/roles.hpp>

#include "collate_support.hpp"
#include "disk.hpp"

namespace SushiAI::Vision::Datasets
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_COLLATOR = "WeightedCollator";
    } // namespace

    Result<std::unique_ptr<const Collator>> WeightedCollator::make(
        std::unique_ptr<const Collator> task) noexcept
    {
        SA_FAIL_IF(task == nullptr, StatusCode::InvalidDescription,
                   "{}: there is no task collator", K_COLLATOR);
        SA_FAIL_IF(Data::find_target(task->targets(), Data::K_ROLE_SAMPLE_WEIGHT) != nullptr,
                   StatusCode::InvalidDescription, "{}: the task already writes '{}'",
                   K_COLLATOR, Data::K_ROLE_SAMPLE_WEIGHT);

        return Detail::at_boundary(K_COLLATOR, [&]() -> Result<std::unique_ptr<const Collator>>
        {
            std::vector<Data::TargetDescription> targets = task->targets();
            targets.push_back(Data::TargetDescription{
                std::string(Data::K_ROLE_SAMPLE_WEIGHT), Shape{}, DType::Float32, 0});
            return std::unique_ptr<const Collator>(
                new WeightedCollator(std::move(task), std::move(targets)));
        });
    }

    Status WeightedCollator::collate(const SampleList& list,
                                     SushiRuntime::span<const FittedSample> samples,
                                     Data::Batch& batch) const
    {
        SA_TRY(inner_->collate(list, samples, batch));
        SA_TRY_ASSIGN(SushiBLAS::Tensor* const weights,
                      Detail::role_tensor(batch, Data::K_ROLE_SAMPLE_WEIGHT, DType::Float32,
                                          static_cast<std::int64_t>(samples.size()),
                                          K_COLLATOR));

        float* const out = weights->data_as<float>();
        for (std::size_t i = 0; i < samples.size(); ++i)
            out[i] = samples[i].weight;

        return Status();
    }
} // namespace SushiAI::Vision::Datasets
