/**************************************************************************/
/* switch_transform.cpp                                                   */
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
 * @file switch_transform.cpp
 * @brief Implements the per-batch draw between two batch transforms.
 * @author Mustafa Garip
 */

#include <SushiAI/data/switch_transform.hpp>

#include <algorithm>

#include <SushiAI/seam/seam.hpp>

#include "stream.hpp"

namespace SushiAI::Data
{
    namespace
    {
        /** @brief Separates the switch's draw from the transforms it switches. */
        constexpr std::uint64_t K_SWITCH_SALT = 0x53776974ull;

        /** @brief Returns whether two descriptions name the same tensor. */
        [[nodiscard]] bool is_same(const TargetDescription& a, const TargetDescription& b) noexcept
        {
            return a.role == b.role && a.sample_shape == b.sample_shape && a.dtype == b.dtype &&
                   a.classes == b.classes;
        }
    } // namespace

    Result<std::unique_ptr<SwitchTransform>> SwitchTransform::make(
        std::unique_ptr<BatchTransform> first, std::unique_ptr<BatchTransform> second,
        double second_probability) noexcept
    {
        SA_FAIL_IF(first == nullptr || second == nullptr, StatusCode::InvalidDescription,
                   "mixup_cutmix: a switch needs two transforms");
        SA_FAIL_IF(!(second_probability >= 0.0 && second_probability <= 1.0),
                   StatusCode::InvalidDescription,
                   "mixup_cutmix: a switch probability of {} is outside [0, 1]",
                   second_probability);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<SwitchTransform>(new SwitchTransform(
                std::move(first), std::move(second), second_probability));
        });
    }

    Result<std::vector<TargetDescription>> SwitchTransform::describe(
        const InputDescription& input,
        const std::vector<TargetDescription>& targets) const noexcept
    {
        SA_TRY_ASSIGN(std::vector<TargetDescription> published, first_->describe(input, targets));
        SA_TRY_ASSIGN(const std::vector<TargetDescription> other,
                      second_->describe(input, targets));
        SA_FAIL_IF(!std::equal(published.begin(), published.end(), other.begin(), other.end(),
                               is_same),
                   StatusCode::InvalidDescription,
                   "mixup_cutmix: '{}' and '{}' publish different targets", first_->name(),
                   second_->name());

        return Result<std::vector<TargetDescription>>(std::move(published));
    }

    Status SwitchTransform::apply(const Batch& source, const BatchDraw& draw,
                                  Batch& batch) const noexcept
    {
        Sampling::Stream stream(draw.seed, draw.epoch, draw.batch_index, K_SWITCH_SALT);
        const BatchTransform& chosen =
            stream.uniform() < second_probability_ ? *second_ : *first_;
        return chosen.apply(source, draw, batch);
    }
} // namespace SushiAI::Data
