/**************************************************************************/
/* random_erasing_transform.cpp                                           */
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
 * @file random_erasing_transform.cpp
 * @brief Erases one box of each chosen image of a batch.
 * @author Mustafa Garip
 */

#include <SushiAI/data/random_erasing_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <SushiAI/seam/seam.hpp>

#include "mix_rows.hpp"
#include "stream.hpp"

namespace SushiAI::Data
{
    namespace
    {
        /** @brief Separates random erasing's draws from the other transforms'. */
        constexpr std::uint64_t K_ERASING_SALT = 0x45726173ull;

        /** @brief Returns the extent of a box side of @p wanted pixels within @p limit. */
        [[nodiscard]] std::int64_t side_within(double wanted, std::int64_t limit) noexcept
        {
            return std::clamp<std::int64_t>(std::llround(wanted), 1, limit);
        }
    } // namespace

    Result<std::unique_ptr<RandomErasingTransform>> RandomErasingTransform::make(
        const RandomErasingSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.min_area > 0.0 && settings.min_area <= settings.max_area &&
                     settings.max_area < 1.0),
                   StatusCode::InvalidDescription,
                   "random_erasing: areas of {} to {} are not within 0 < min <= max < 1",
                   settings.min_area, settings.max_area);
        SA_FAIL_IF(!(settings.min_aspect > 0.0 && settings.min_aspect <= 1.0),
                   StatusCode::InvalidDescription,
                   "random_erasing: a 'min_aspect' of {} is not in (0, 1]", settings.min_aspect);
        SA_TRY(Mixing::check_settings(1.0, settings.gate, "random_erasing"));

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<RandomErasingTransform>(new RandomErasingTransform(settings));
        });
    }

    Result<std::vector<TargetDescription>> RandomErasingTransform::describe(
        const InputDescription& input,
        const std::vector<TargetDescription>& targets) const noexcept
    {
        SA_FAIL_IF(input.dtype != DType::Float32 || input.sample_shape.rank() != 3,
                   StatusCode::Incompatible,
                   "random_erasing: a {} sample of shape {} is no float32 [H, W, C] image",
                   dtype_name(input.dtype), input.sample_shape.to_string());

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return targets;
        });
    }

    Status RandomErasingTransform::apply(const Batch& source, const BatchDraw& draw,
                                         Batch& batch) const noexcept
    {
        SA_TRY(Mixing::mix_rows(source, Mixing::Mix{}, batch, name()));

        const std::int64_t rows = batch.inputs.shape[0];
        const std::int64_t height = batch.inputs.shape[1];
        const std::int64_t width = batch.inputs.shape[2];
        const std::int64_t channels = batch.inputs.shape[3];
        const double span = std::log(1.0 / settings_.min_aspect);
        Sampling::Stream stream(draw.seed, draw.epoch, draw.batch_index, K_ERASING_SALT);

        for (std::int64_t row = 0; row < rows; ++row)
        {
            // Every row draws all five numbers, so one row's gate moves no other row's box.
            const double gate = stream.uniform();
            const double area = static_cast<double>(height * width) *
                                (settings_.min_area + stream.uniform() *
                                                          (settings_.max_area - settings_.min_area));
            const double aspect = std::exp((2.0 * stream.uniform() - 1.0) * span);
            const double down = stream.uniform();
            const double across = stream.uniform();
            if (!Mixing::is_open(settings_.gate, draw, gate))
                continue;

            const std::int64_t tall = side_within(std::sqrt(area * aspect), height);
            const std::int64_t wide = side_within(std::sqrt(area / aspect), width);
            const auto top = static_cast<std::int64_t>(down * static_cast<double>(height - tall + 1));
            const auto left =
                static_cast<std::int64_t>(across * static_cast<double>(width - wide + 1));

            float* const image = batch.inputs.data_as<float>() + row * height * width * channels;
            for (std::int64_t line = top; line < top + tall; ++line)
            {
                float* const first = image + (line * width + left) * channels;
                std::fill(first, first + wide * channels, 0.0f);
            }
        }

        return Status();
    }
} // namespace SushiAI::Data
