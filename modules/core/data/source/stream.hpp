/**************************************************************************/
/* stream.hpp                                                             */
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
 * @file stream.hpp
 * @brief Declares a seeded stream of uniform, gamma and beta draws.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiAI::Data::Sampling
{
    /**
     * @brief Draws a sequence fixed by its key, the same on any thread.
     *
     * Gamma and beta are drawn here because std's distributions differ between libraries.
     */
    class Stream final
    {
        public:
            /** @brief Starts the sequence of @p seed at @p epoch, @p index and @p salt. */
            Stream(std::uint64_t seed, std::int64_t epoch, std::uint64_t index,
                   std::uint64_t salt) noexcept;

            /** @brief Returns a value in [0, 1). */
            [[nodiscard]] double uniform() noexcept;

            /** @brief Returns a value in [0, bound); @p bound is at least 1. */
            [[nodiscard]] std::uint64_t below(std::uint64_t bound) noexcept;

            /** @brief Returns a standard normal value. */
            [[nodiscard]] double normal() noexcept;

            /** @brief Returns a Gamma(@p shape, 1) value; @p shape is positive. */
            [[nodiscard]] double gamma(double shape) noexcept;

            /** @brief Returns a Beta(@p alpha, @p alpha) value; @p alpha is positive. */
            [[nodiscard]] double beta(double alpha) noexcept;

        private:
            /** @brief Advances the state and returns its mix. */
            [[nodiscard]] std::uint64_t next() noexcept;

            /// @brief Holds the splitmix64 state.
            std::uint64_t state_;
    };
} // namespace SushiAI::Data::Sampling
