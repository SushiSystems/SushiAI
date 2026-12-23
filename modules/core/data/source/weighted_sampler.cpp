/**************************************************************************/
/* weighted_sampler.cpp                                                   */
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
 * @file weighted_sampler.cpp
 * @brief Implements systematic sampling over the running sum of expected counts.
 * @author Mustafa Garip
 */

#include <SushiAI/data/weighted_sampler.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/data/epoch_permutation.hpp>

#include "stream.hpp"

namespace SushiAI
{
    namespace Data
    {
        namespace
        {
            /** @brief Separates the offset's draw from the shuffle and the transforms. */
            constexpr std::uint64_t K_OFFSET_SALT = 0x57656967ull;
        } // namespace

        Result<std::unique_ptr<WeightedSampler>> WeightedSampler::make(
            const std::vector<double>& weights, std::size_t length, std::uint64_t seed) noexcept
        {
            double total = 0.0;
            for (const double weight : weights)
            {
                SA_FAIL_IF(!(weight >= 0.0) || !std::isfinite(weight),
                           StatusCode::InvalidDescription,
                           "sampler: a weight of {} is negative or not finite", weight);
                total += weight;
            }
            SA_FAIL_IF(!(total > 0.0) || length == 0, StatusCode::InvalidDescription,
                       "sampler: {} samples of total weight {} and {} positions draw nothing",
                       weights.size(), total, length);

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<double> sums;
                sums.reserve(weights.size());
                double running = 0.0;
                const double scale = static_cast<double>(length) / total;
                for (const double weight : weights)
                {
                    running += weight;
                    sums.push_back(running * scale);
                }
                // Rounding may leave the end short of length and lose the last position.
                sums.back() = static_cast<double>(length);
                return std::unique_ptr<WeightedSampler>(
                    new WeightedSampler(std::move(sums), length, seed));
            });
        }

        SampleSlot WeightedSampler::at(std::int64_t epoch, std::size_t position) const noexcept
        {
            Sampling::Stream stream(seed_, epoch, 0, K_OFFSET_SALT);
            const double offset = stream.uniform();
            const auto place = static_cast<double>(
                EpochPermutation(seed_, epoch, length_).at(position));

            const auto found = std::partition_point(
                sums_.begin(), sums_.end(), [offset, place](double sum)
            {
                return std::floor(sum + offset) <= place;
            });
            const auto sample = static_cast<std::size_t>(found - sums_.begin());
            const double start =
                sample == 0 ? 0.0 : std::floor(sums_[sample - 1] + offset);

            return SampleSlot{sample, static_cast<std::uint32_t>(place - start)};
        }
    } // namespace Data
} // namespace SushiAI
