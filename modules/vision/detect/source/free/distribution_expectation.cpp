/**************************************************************************/
/* distribution_expectation.cpp                                           */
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
 * @file distribution_expectation.cpp
 * @brief Implements the expected distance of a side whose output is a distribution over bins.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/free/distribution_expectation.md
 */

#include <SushiAI/vision/detect/free/distribution_expectation.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/float_order.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Free
    {
        namespace
        {
            /** @brief Returns InvalidDescription unless every side has its bins, all finite. */
            [[nodiscard]] Status check_logits(SushiRuntime::span<const float> logits,
                                              std::int64_t reg_max, std::size_t distances) noexcept
            {
                SA_FAIL_IF(reg_max < 1, StatusCode::InvalidDescription,
                           "reg_max must be positive; got {}", reg_max);
                SA_FAIL_IF(distances % K_BOX_VALUES != 0
                               || logits.size() != distances * static_cast<std::size_t>(reg_max),
                           StatusCode::InvalidDescription,
                           "[B, A, 4] distances take [B, A, 4 * {}] bin logits; got {} logits for "
                           "{} values",
                           reg_max, logits.size(), distances);

                const std::int64_t bad = first_non_finite(logits);
                SA_FAIL_IF(bad >= 0, StatusCode::InvalidDescription,
                           "bin logit {} is not finite: {}", bad,
                           logits[static_cast<std::size_t>(bad)]);
                return Status();
            }

            /** @brief Returns the mean bin index under the softmax of @p count @p logits. */
            [[nodiscard]] float mean_bin(const float* logits, std::int64_t count) noexcept
            {
                const double peak = *std::max_element(logits, logits + count);
                double total = 0.0;
                double weighted = 0.0;
                for (std::int64_t bin = 0; bin < count; ++bin)
                {
                    const double weight = std::exp(static_cast<double>(logits[bin]) - peak);
                    total += weight;
                    weighted += weight * static_cast<double>(bin);
                }
                return static_cast<float>(weighted / total);
            }
        } // namespace

        Status expect_distances(SushiRuntime::span<const float> logits, std::int64_t reg_max,
                                SushiRuntime::span<float> distances) noexcept
        {
            SA_TRY(check_logits(logits, reg_max, distances.size()));

            if (reg_max == 1)
            {
                std::copy(logits.begin(), logits.end(), distances.begin());
                return Status();
            }

            const float* bins = logits.data();
            for (std::size_t side = 0; side < distances.size(); ++side, bins += reg_max)
                distances[side] = mean_bin(bins, reg_max);
            return Status();
        }

        void fill_distribution_projection(SushiRuntime::span<float> projection) noexcept
        {
            std::iota(projection.begin(), projection.end(), 0.0f);
        }

    } // namespace Vision::Detect::Free
} // namespace SushiAI
