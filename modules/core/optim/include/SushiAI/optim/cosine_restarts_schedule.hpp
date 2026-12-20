/**************************************************************************/
/* cosine_restarts_schedule.hpp                                           */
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
 * @file cosine_restarts_schedule.hpp
 * @brief Declares the learning rate that follows half a cosine again and again.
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
        /**
         * @brief Holds the learning rate of every update: a linear warm-up, then cycles of
         *        half a cosine, each restarting at the base rate.
         *
         * Updates are numbered from 1; iteration 0 is the state before any update.
         */
        struct CosineRestartsSchedule
        {
            /** @brief Holds the rate the warm-up ends at and every cycle starts from. */
            double base_rate = 0.0;

            /** @brief Holds the iterations the warm-up lasts; 0 means there is no warm-up. */
            std::int64_t warmup_iterations = 0;

            /** @brief Holds the iterations the first cycle lasts; at least 1. */
            std::int64_t first_cycle_iterations = 0;

            /** @brief Holds what the length of a cycle is multiplied by for the next; 1 or more. */
            std::int64_t cycle_multiplier = 1;

            /** @brief Holds the rate every cycle decays towards. */
            double final_rate = 0.0;

            /**
             * @brief Returns the learning rate of update @p iteration.
             * @param iteration Update number from 0; the first update passes 1.
             * @return The linear warm-up below warmup_iterations; afterwards final_rate plus
             *         (base_rate - final_rate) * (1 + cos(pi * position / length)) / 2, over
             *         the position inside the cycle of the iteration and that cycle's length.
             * @pre validate_cosine_restarts_schedule succeeds; a negative iteration is fatal.
             */
            [[nodiscard]] double rate_at(std::int64_t iteration) const noexcept;

            /** @brief Returns the line a run prints for this schedule. */
            [[nodiscard]] std::string describe() const noexcept;
        };

        /**
         * @brief Checks that a schedule holds values rate_at can use.
         * @return Success, or InvalidDescription for a negative warm-up length, a first cycle
         *         shorter than one iteration, a multiplier below 1, or a final rate that is
         *         negative, not a number or above base_rate.
         */
        [[nodiscard]] Status validate_cosine_restarts_schedule(
            const CosineRestartsSchedule& schedule) noexcept;

    } // namespace Optim
} // namespace SushiAI
