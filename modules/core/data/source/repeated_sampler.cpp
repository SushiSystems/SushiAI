/**************************************************************************/
/* repeated_sampler.cpp                                                   */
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
 * @file repeated_sampler.cpp
 * @brief Implements the position of a copy within a shuffled epoch.
 * @author Mustafa Garip
 */

#include <SushiAI/data/repeated_sampler.hpp>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/data/epoch_permutation.hpp>

namespace SushiAI
{
    namespace Data
    {
        Result<std::unique_ptr<RepeatedSampler>> RepeatedSampler::make(
            std::size_t count, std::uint32_t copies, std::uint64_t seed) noexcept
        {
            SA_FAIL_IF(count == 0 || copies == 0, StatusCode::InvalidDescription,
                       "sampler: {} samples read {} times each draw nothing", count, copies);

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<RepeatedSampler>(new RepeatedSampler(count, copies, seed));
            });
        }

        SampleSlot RepeatedSampler::at(std::int64_t epoch, std::size_t position) const noexcept
        {
            const EpochPermutation order(seed_, epoch, count_);
            return SampleSlot{static_cast<std::size_t>(order.at(position / copies_)),
                              static_cast<std::uint32_t>(position % copies_)};
        }
    } // namespace Data
} // namespace SushiAI
