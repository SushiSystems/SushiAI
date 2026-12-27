/**************************************************************************/
/* top_k.cpp                                                              */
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
 * @file top_k.cpp
 * @brief Implements the selection of the k largest values.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/top_k.md
 */

#include <SushiAI/vision/detect/top_k.hpp>

#include <algorithm>
#include <cstddef>
#include <numeric>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/float_order.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        void select_top_k(SushiRuntime::span<const float> values, std::int64_t k,
                          std::vector<std::int64_t>& indices) noexcept
        {
            SA_FATAL_IF(k < 0 || static_cast<std::size_t>(k) > values.size(),
                        "a top-k of {} was asked of {} values", k, values.size());

            // The index breaks every tie, so the order is total and the partial sort is stable.
            const auto comes_first = [values](std::int64_t left, std::int64_t right)
            {
                const float a = values[static_cast<std::size_t>(left)];
                const float b = values[static_cast<std::size_t>(right)];
                if (ranks_above(a, b))
                    return true;

                return !ranks_above(b, a) && left < right;
            };

            indices.resize(values.size());
            std::iota(indices.begin(), indices.end(), std::int64_t{0});
            std::partial_sort(indices.begin(), indices.begin() + k, indices.end(), comes_first);
            indices.resize(static_cast<std::size_t>(k));
        }

    } // namespace Vision::Detect
} // namespace SushiAI
