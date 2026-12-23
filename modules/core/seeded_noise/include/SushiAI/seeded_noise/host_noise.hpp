/**************************************************************************/
/* host_noise.hpp                                                         */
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
 * @file host_noise.hpp
 * @brief Declares HostNoise, a seeded stream of values for filling test tensors.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/hash/splitmix64.hpp>

namespace SushiAI
{
    namespace Test
    {
        /**
         * @brief Generates a reproducible value stream for filling test tensors.
         */
        class HostNoise
        {
            public:
                /** @brief Seeds the stream. */
                explicit HostNoise(std::uint64_t seed) noexcept : state_(seed)
                {

                }

                /** @brief Returns the next value, roughly uniform in (-scale, scale). */
                double next(double scale = 1.0) noexcept
                {
                    state_ += Hash::K_SPLITMIX64_INCREMENT;
                    const std::uint64_t z = Hash::splitmix64_mix(state_);

                    const double unit = static_cast<double>(z >> 11)
                                      / static_cast<double>(1ull << 53);
                    return (unit * 2.0 - 1.0) * scale;
                }

                /** @brief Fills @p values with next(@p scale). */
                void fill(SushiRuntime::span<double> values, double scale = 1.0) noexcept
                {
                    for (double& v : values) v = next(scale);
                }

            private:
                /** @brief Holds the splitmix state. */
                std::uint64_t state_;
        };

    } // namespace Test
} // namespace SushiAI
