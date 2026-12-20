/**************************************************************************/
/* inverse_sqrt_schedule.hpp                                              */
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
 * @file inverse_sqrt_schedule.hpp
 * @brief Declares the learning rate that warms up and then falls as the inverse square root.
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
         * @brief Holds the learning rate of every update: a linear warm-up, then a fall with
         *        the inverse square root of the iteration, down to a floor.
         *
         * Updates are numbered from 1; iteration 0 is the state before any update.
         */
        struct InverseSqrtSchedule
        {
            /** @brief Holds the rate the warm-up ends at and the fall starts from. */
            double base_rate = 0.0;

            /** @brief Holds the iterations the warm-up lasts; at least 1. */
            std::int64_t warmup_iterations = 0;

            /** @brief Holds the rate the fall never goes below. */
            double final_rate = 0.0;

            /**
             * @brief Returns the learning rate of update @p iteration.
             * @param iteration Update number from 0; the first update passes 1.
             * @return base_rate * iteration / warmup_iterations below warmup_iterations;
             *         from it on, the larger of final_rate and
             *         base_rate * sqrt(warmup_iterations / iteration).
             * @pre validate_inverse_sqrt_schedule succeeds; a negative iteration is fatal.
             */
            [[nodiscard]] double rate_at(std::int64_t iteration) const noexcept;

            /** @brief Returns the line a run prints for this schedule. */
            [[nodiscard]] std::string describe() const noexcept;
        };

        /**
         * @brief Checks that a schedule holds values rate_at can use.
         * @return Success, or InvalidDescription for a warm-up shorter than one iteration, or
         *         a final rate that is negative, not a number or above base_rate.
         */
        [[nodiscard]] Status validate_inverse_sqrt_schedule(
            const InverseSqrtSchedule& schedule) noexcept;

    } // namespace Optim
} // namespace SushiAI
