/**************************************************************************/
/* float_order.hpp                                                        */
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
 * @file float_order.hpp
 * @brief Declares the finiteness scan and the descending order that tolerate NaN.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <SushiRuntime/core/span.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        /**
         * @brief Returns the index of the first NaN or infinity in @p values, or -1 if none.
         */
        inline std::int64_t first_non_finite(SushiRuntime::span<const float> values) noexcept
        {
            constexpr std::size_t K_BLOCK = 1024;
            for (std::size_t first = 0; first < values.size(); first += K_BLOCK)
            {
                // A block is searched only once it is known to hold one, so the scan vectorises.
                const std::size_t last = std::min(first + K_BLOCK, values.size());
                unsigned found = 0;
                for (std::size_t at = first; at < last; ++at)
                    found |= std::fabs(values[at]) <= std::numeric_limits<float>::max() ? 0u : 1u;

                for (std::size_t at = first; found != 0 && at < last; ++at)
                {
                    if (!std::isfinite(values[at]))
                        return static_cast<std::int64_t>(at);
                }
            }
            return -1;
        }

        /**
         * @brief Returns whether @p left ranks strictly before @p right, largest value first.
         * @return A NaN ranks below every number and equal to another NaN, so the relation is a
         *         strict weak ordering whatever the data holds.
         */
        inline bool ranks_above(float left, float right) noexcept
        {
            if (std::isnan(left))
                return false;
            if (std::isnan(right))
                return true;
            return left > right;
        }

    } // namespace Vision::Detect
} // namespace SushiAI
