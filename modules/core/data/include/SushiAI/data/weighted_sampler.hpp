/**************************************************************************/
/* weighted_sampler.hpp                                                   */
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
 * @file weighted_sampler.hpp
 * @brief Declares sampling in which each sample is drawn in proportion to its weight.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/data/index_sampler.hpp>

namespace SushiAI
{
    namespace Data
    {
        /**
         * @brief Draws each sample floor(c) or ceil(c) times per epoch, c its share of them.
         *
         * Systematic sampling over the running sum of expected counts, then a keyed shuffle:
         * expected counts are exact, the variance is below drawing with replacement, and a
         * position is found by binary search with nothing stored per epoch. Copies of one
         * sample in an epoch are numbered, so augmentation draws each anew.
         */
        class WeightedSampler final : public IndexSampler
        {
            public:
                /**
                 * @brief Builds the sampler.
                 * @param weights One weight per sample, each finite and at least 0.
                 * @param length Positions per epoch, at least 1.
                 * @return It, or InvalidDescription for no sample, a weight that is negative
                 *         or not finite, a zero sum or a length of 0.
                 */
                [[nodiscard]] static Result<std::unique_ptr<WeightedSampler>> make(
                    const std::vector<double>& weights, std::size_t length,
                    std::uint64_t seed) noexcept;

                [[nodiscard]] std::size_t size() const noexcept override { return length_; }

                [[nodiscard]] SampleSlot at(std::int64_t epoch,
                                            std::size_t position) const noexcept override;

            private:
                /** @brief Stores the running sums make() built. */
                WeightedSampler(std::vector<double> sums, std::size_t length,
                                std::uint64_t seed) noexcept
                    : sums_(std::move(sums)), length_(length), seed_(seed)
                {

                }

                /// @brief Holds the running sum of expected counts, ending at length_.
                std::vector<double> sums_;

                /// @brief Holds the positions per epoch.
                std::size_t length_;

                /// @brief Holds the seed of the offset and the shuffle.
                std::uint64_t seed_;
        };
    } // namespace Data
} // namespace SushiAI
