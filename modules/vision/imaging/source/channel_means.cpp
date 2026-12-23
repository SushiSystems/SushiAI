/**************************************************************************/
/* channel_means.cpp                                                      */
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
 * @file channel_means.cpp
 * @brief Implements the per-channel mean of an image.
 * @author Mustafa Garip
 */

#include "channel_means.hpp"

#include <cstddef>

namespace SushiAI::Vision::Imaging::Detail
{
    std::array<std::uint8_t, K_MAX_CHANNELS> channel_means(ImageView source) noexcept
    {
        const auto channels = static_cast<std::size_t>(source.channels());
        std::array<std::uint64_t, K_MAX_CHANNELS> sums{};

        for (std::int32_t y = 0; y < source.height(); ++y)
        {
            const std::uint8_t* in = source.row(y);
            for (std::int32_t x = 0; x < source.width(); ++x, in += channels)
            {
                for (std::size_t c = 0; c < channels; ++c)
                    sums[c] += in[c];
            }
        }

        const std::uint64_t count = static_cast<std::uint64_t>(source.height()) *
                                    static_cast<std::uint64_t>(source.width());
        std::array<std::uint8_t, K_MAX_CHANNELS> means{};
        for (std::size_t c = 0; c < channels && count > 0; ++c)
            means[c] = static_cast<std::uint8_t>((sums[c] + count / 2) / count);

        return means;
    }
} // namespace SushiAI::Vision::Imaging::Detail
