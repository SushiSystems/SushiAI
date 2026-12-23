/**************************************************************************/
/* index_sampler.hpp                                                      */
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
 * @file index_sampler.hpp
 * @brief Declares the order in which an epoch draws its samples.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace SushiAI
{
    namespace Data
    {
        /** @brief Holds the sample one position of an epoch reads. */
        struct SampleSlot
        {
            std::size_t sample = 0;  /**< Index of the sample. */
            std::uint32_t copy = 0;  /**< Which of the epoch's draws of it, for augmentation. */
        };

        /**
         * @brief Maps each position of an epoch to a sample.
         *
         * A sampler's answer depends on the epoch and the position alone, so any thread may
         * ask for any position in any order.
         */
        class IndexSampler
        {
            public:
                virtual ~IndexSampler() = default;

                /** @brief Returns the positions of an epoch, the same for every epoch. */
                [[nodiscard]] virtual std::size_t size() const noexcept = 0;

                /**
                 * @brief Returns what @p position of @p epoch reads.
                 * @pre @p position is below size().
                 */
                [[nodiscard]] virtual SampleSlot at(std::int64_t epoch,
                                                    std::size_t position) const noexcept = 0;
        };
    } // namespace Data
} // namespace SushiAI
