/**************************************************************************/
/* stream.cpp                                                             */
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
 * @file stream.cpp
 * @brief Implements splitmix64 draws, Box-Muller and Marsaglia-Tsang.
 * @author Mustafa Garip
 */

#include "stream.hpp"

#include <cmath>

#include <SushiAI/hash/splitmix64.hpp>

namespace SushiAI::Data::Sampling
{
    namespace
    {
        using Hash::K_SPLITMIX64_INCREMENT;
        using Hash::splitmix64_mix;

        constexpr double K_TWO_PI = 6.283185307179586;
    } // namespace

    Stream::Stream(std::uint64_t seed, std::int64_t epoch, std::uint64_t index,
                   std::uint64_t salt) noexcept
    {
        const std::uint64_t run = splitmix64_mix(seed + K_SPLITMIX64_INCREMENT);
        const std::uint64_t pass = splitmix64_mix(run ^ static_cast<std::uint64_t>(epoch));
        state_ = splitmix64_mix(pass ^ index) ^ splitmix64_mix(salt + K_SPLITMIX64_INCREMENT);
    }

    std::uint64_t Stream::next() noexcept
    {
        state_ += K_SPLITMIX64_INCREMENT;
        return splitmix64_mix(state_);
    }

    double Stream::uniform() noexcept
    {
        return static_cast<double>(next() >> 11) * 0x1.0p-53;
    }

    std::uint64_t Stream::below(std::uint64_t bound) noexcept
    {
        const auto value = static_cast<std::uint64_t>(uniform() * static_cast<double>(bound));
        return value < bound ? value : bound - 1;
    }

    double Stream::normal() noexcept
    {
        const double radius = std::sqrt(-2.0 * std::log(1.0 - uniform()));
        return radius * std::cos(K_TWO_PI * uniform());
    }

    double Stream::gamma(double shape) noexcept
    {
        if (shape < 1.0)
        {
            const double u = 1.0 - uniform();
            return gamma(shape + 1.0) * std::pow(u, 1.0 / shape);
        }

        const double d = shape - 1.0 / 3.0;
        const double c = 1.0 / std::sqrt(9.0 * d);
        for (;;)
        {
            const double x = normal();
            const double base = 1.0 + c * x;
            if (base <= 0.0)
                continue;
            const double v = base * base * base;
            const double u = 1.0 - uniform();
            if (std::log(u) < 0.5 * x * x + d * (1.0 - v + std::log(v)))
                return d * v;
        }
    }

    double Stream::beta(double alpha) noexcept
    {
        const double a = gamma(alpha);
        const double b = gamma(alpha);
        const double sum = a + b;
        return sum > 0.0 ? a / sum : 0.5;
    }
} // namespace SushiAI::Data::Sampling
