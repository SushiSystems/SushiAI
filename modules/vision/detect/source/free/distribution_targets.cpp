/**************************************************************************/
/* distribution_targets.cpp                                               */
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
 * @file distribution_targets.cpp
 * @brief Implements the bin weights that spread a target distance over its two nearest bins.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/free/distribution_targets.md
 */

#include <SushiAI/vision/detect/free/distribution_targets.hpp>

#include <algorithm>
#include <cstddef>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/float_order.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Free
    {
        namespace
        {
            /** @brief Returns InvalidDescription naming the first value of @p values not finite. */
            [[nodiscard]] Status check_finite(SushiRuntime::span<const float> values,
                                              const char* name) noexcept
            {
                const std::int64_t bad = first_non_finite(values);
                SA_FAIL_IF(bad >= 0, StatusCode::InvalidDescription, "{} {} is not finite: {}",
                           name, bad, values[static_cast<std::size_t>(bad)]);
                return Status();
            }

            /** @brief Returns InvalidDescription unless the three arrays fit @p reg_max bins. */
            [[nodiscard]] Status check_sizes(std::size_t targets, std::size_t normalized,
                                             std::int64_t reg_max, std::size_t weights) noexcept
            {
                SA_FAIL_IF(reg_max < 2, StatusCode::InvalidDescription,
                           "a target is spread over a reg_max of at least 2 bins; got {}", reg_max);
                SA_FAIL_IF(targets != normalized * K_BOX_VALUES
                               || weights != targets * static_cast<std::size_t>(reg_max),
                           StatusCode::InvalidDescription,
                           "[B, A, 4] target distances and [B, A] weights fill [B, A, 4 * {}] bin "
                           "weights; got {}, {} and {} values",
                           reg_max, targets, normalized, weights);
                return Status();
            }
        } // namespace

        Status fill_distribution_weights(SushiRuntime::span<const float> target_distances,
                                         SushiRuntime::span<const float> normalized_weight,
                                         std::int64_t reg_max,
                                         SushiRuntime::span<float> weights) noexcept
        {
            SA_TRY(check_sizes(target_distances.size(), normalized_weight.size(), reg_max,
                               weights.size()));
            SA_TRY(check_finite(target_distances, "target distance"));
            SA_TRY(check_finite(normalized_weight, "normalized weight"));

            // The margin keeps the bin above the target inside the side's bins.
            const float ceiling = static_cast<float>(reg_max - 1) - K_DISTRIBUTION_MARGIN;
            std::fill(weights.begin(), weights.end(), 0.0f);
            for (std::size_t side = 0; side < target_distances.size(); ++side)
            {
                const float target = std::clamp(target_distances[side], 0.0f, ceiling);
                const std::size_t below = static_cast<std::size_t>(target);
                const float share_above = target - static_cast<float>(below);
                const float share = normalized_weight[side / K_BOX_VALUES]
                                  / static_cast<float>(K_BOX_VALUES);

                float* const bins = weights.data() + side * static_cast<std::size_t>(reg_max);
                bins[below] = (1.0f - share_above) * share;
                bins[below + 1] = share_above * share;
            }
            return Status();
        }

    } // namespace Vision::Detect::Free
} // namespace SushiAI
