/**************************************************************************/
/* wsd_schedule.hpp                                                       */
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
 * @file wsd_schedule.hpp
 * @brief Declares the learning rate that warms up, holds its base rate and then decays.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names the curve the decay of a WSDSchedule follows. */
        enum class DecayShape : std::uint8_t
        {
            Linear, /**< The rate falls by the same amount each update; a file spells "linear". */
            Cosine, /**< The rate follows half a cosine; a file spells "cosine". */
            Sqrt,   /**< The rate falls as 1 - sqrt(progress); a file spells "sqrt". */
        };

        /**
         * @brief Returns how a schedule section spells @p shape.
         * @return A null-terminated literal owned by the library; never null.
         */
        [[nodiscard]] const char* decay_shape_name(DecayShape shape) noexcept;

        /**
         * @brief Holds the learning rate of every update: a linear warm-up, a stable stretch at
         *        the base rate, then a decay to the final rate.
         *
         * Updates are numbered from 1; iteration 0 is the state before any update.
         */
        struct WSDSchedule
        {
            /** @brief Holds the rate the warm-up ends at and the stable stretch keeps. */
            double base_rate = 0.0;

            /** @brief Holds the iterations the warm-up lasts; 0 means there is no warm-up. */
            std::int64_t warmup_iterations = 0;

            /** @brief Holds the iterations the rate stays at base_rate after the warm-up. */
            std::int64_t stable_iterations = 0;

            /** @brief Holds the iterations the decay lasts; the rate is final_rate after it. */
            std::int64_t decay_iterations = 0;

            /** @brief Names the curve the decay follows. */
            DecayShape decay_shape = DecayShape::Linear;

            /** @brief Holds the rate the decay ends at and every later update uses. */
            double final_rate = 0.0;

            /**
             * @brief Returns the learning rate of update @p iteration.
             * @param iteration Update number from 0; the first update passes 1.
             * @return base_rate * iteration / warmup_iterations in the warm-up; base_rate in
             *         the stable stretch; final_rate plus (base_rate - final_rate) times the
             *         weight of decay_shape in the decay; final_rate after it.
             * @pre validate_wsd_schedule succeeds; a negative iteration is fatal.
             */
            [[nodiscard]] double rate_at(std::int64_t iteration) const noexcept;

            /** @brief Returns the line a run prints for this schedule. */
            [[nodiscard]] std::string describe() const noexcept;
        };

        /**
         * @brief Checks that a schedule holds values rate_at can use.
         * @return Success, or InvalidDescription for a negative warm-up or stable length, a
         *         decay that is not at least one iteration long, or a final rate that is
         *         negative, not a number or above base_rate.
         */
        [[nodiscard]] Status validate_wsd_schedule(const WSDSchedule& schedule) noexcept;

    } // namespace Optim
} // namespace SushiAI
