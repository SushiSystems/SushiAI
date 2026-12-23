/**************************************************************************/
/* cutmix_transform.cpp                                                   */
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
 * @file cutmix_transform.cpp
 * @brief Implements the draw of CutMix's box and the area it keeps.
 * @author Mustafa Garip
 */

#include <SushiAI/data/cutmix_transform.hpp>

#include <algorithm>
#include <cmath>

#include <SushiAI/seam/seam.hpp>

#include "mix_rows.hpp"
#include "stream.hpp"

namespace SushiAI::Data
{
    namespace
    {
        /** @brief Separates CutMix's draws from the other transforms'. */
        constexpr std::uint64_t K_CUTMIX_SALT = 0x4375744Dull;

        /**
         * @brief Returns the box of @p weight's complement around a drawn centre.
         *
         * Clipping shrinks the box, so the caller weighs the targets by the clipped area.
         */
        [[nodiscard]] Mixing::Region draw_region(std::int64_t height, std::int64_t width,
                                                 double weight, Sampling::Stream& stream) noexcept
        {
            const double side = std::sqrt(1.0 - weight);
            const auto cut_height = static_cast<std::int64_t>(static_cast<double>(height) * side);
            const auto cut_width = static_cast<std::int64_t>(static_cast<double>(width) * side);
            const auto row = static_cast<std::int64_t>(
                stream.below(static_cast<std::uint64_t>(height)));
            const auto column = static_cast<std::int64_t>(
                stream.below(static_cast<std::uint64_t>(width)));

            const std::int64_t top = std::clamp<std::int64_t>(row - cut_height / 2, 0, height);
            const std::int64_t bottom =
                std::clamp<std::int64_t>(row + (cut_height + 1) / 2, 0, height);
            const std::int64_t left = std::clamp<std::int64_t>(column - cut_width / 2, 0, width);
            const std::int64_t right =
                std::clamp<std::int64_t>(column + (cut_width + 1) / 2, 0, width);
            return Mixing::Region{top, left, bottom - top, right - left};
        }
    } // namespace

    Result<std::unique_ptr<CutMixTransform>> CutMixTransform::make(
        const CutMixSettings& settings) noexcept
    {
        SA_TRY(Mixing::check_settings(settings.alpha, settings.gate, "cutmix"));

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<CutMixTransform>(new CutMixTransform(settings));
        });
    }

    Result<std::vector<TargetDescription>> CutMixTransform::describe(
        const InputDescription& input,
        const std::vector<TargetDescription>& targets) const noexcept
    {
        return Mixing::describe_mixed(input, targets, true, name());
    }

    Status CutMixTransform::apply(const Batch& source, const BatchDraw& draw,
                                  Batch& batch) const noexcept
    {
        Sampling::Stream stream(draw.seed, draw.epoch, draw.batch_index, K_CUTMIX_SALT);
        const double gate = stream.uniform();
        const double weight = stream.beta(settings_.alpha);

        Mixing::Mix mix;
        if (Mixing::is_open(settings_.gate, draw, gate))
        {
            const std::int64_t height = source.inputs.shape[1];
            const std::int64_t width = source.inputs.shape[2];
            const Mixing::Region region = draw_region(height, width, weight, stream);
            mix.weight = 1.0 - static_cast<double>(region.height * region.width) /
                                   static_cast<double>(height * width);
            mix.region = region;
        }

        return Mixing::mix_rows(source, mix, batch, name());
    }
} // namespace SushiAI::Data
