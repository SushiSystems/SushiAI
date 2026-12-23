/**************************************************************************/
/* mixup_transform.cpp                                                    */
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
 * @file mixup_transform.cpp
 * @brief Implements the draw of MixUp's blend weight.
 * @author Mustafa Garip
 */

#include <SushiAI/data/mixup_transform.hpp>

#include <SushiAI/seam/seam.hpp>

#include "mix_rows.hpp"
#include "stream.hpp"

namespace SushiAI::Data
{
    namespace
    {
        /** @brief Separates MixUp's draws from the other transforms'. */
        constexpr std::uint64_t K_MIXUP_SALT = 0x4D697855ull;
    } // namespace

    Result<std::unique_ptr<MixUpTransform>> MixUpTransform::make(
        const MixUpSettings& settings) noexcept
    {
        SA_TRY(Mixing::check_settings(settings.alpha, settings.gate, "mixup"));

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<MixUpTransform>(new MixUpTransform(settings));
        });
    }

    Result<std::vector<TargetDescription>> MixUpTransform::describe(
        const InputDescription& input,
        const std::vector<TargetDescription>& targets) const noexcept
    {
        return Mixing::describe_mixed(input, targets, false, name());
    }

    Status MixUpTransform::apply(const Batch& source, const BatchDraw& draw,
                                 Batch& batch) const noexcept
    {
        Sampling::Stream stream(draw.seed, draw.epoch, draw.batch_index, K_MIXUP_SALT);
        const double gate = stream.uniform();
        const double weight = stream.beta(settings_.alpha);

        Mixing::Mix mix;
        if (Mixing::is_open(settings_.gate, draw, gate))
            mix.weight = weight;

        return Mixing::mix_rows(source, mix, batch, name());
    }
} // namespace SushiAI::Data
