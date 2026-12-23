/**************************************************************************/
/* repeated_sampler.hpp                                                   */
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
 * @file repeated_sampler.hpp
 * @brief Declares repeated augmentation, each drawn sample read several times in a row.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/data/index_sampler.hpp>

namespace SushiAI
{
    namespace Data
    {
        /**
         * @brief Reads each sample of a shuffled epoch @c copies times in a row (Hoffer et al.).
         *
         * An epoch keeps as many positions as there are samples, as timm's sampler does, so it
         * sees count/copies of them and a step count does not grow. Copies share a batch.
         */
        class RepeatedSampler final : public IndexSampler
        {
            public:
                /**
                 * @brief Builds the sampler.
                 * @return It, or InvalidDescription for no sample or no copy.
                 */
                [[nodiscard]] static Result<std::unique_ptr<RepeatedSampler>> make(
                    std::size_t count, std::uint32_t copies, std::uint64_t seed) noexcept;

                [[nodiscard]] std::size_t size() const noexcept override { return count_; }

                [[nodiscard]] SampleSlot at(std::int64_t epoch,
                                            std::size_t position) const noexcept override;

            private:
                /** @brief Stores values make() has checked. */
                RepeatedSampler(std::size_t count, std::uint32_t copies,
                                std::uint64_t seed) noexcept
                    : count_(count), copies_(copies), seed_(seed)
                {

                }

                /// @brief Holds the samples.
                std::size_t count_;

                /// @brief Holds the reads of each drawn sample.
                std::uint32_t copies_;

                /// @brief Holds the seed of the shuffle.
                std::uint64_t seed_;
        };
    } // namespace Data
} // namespace SushiAI
