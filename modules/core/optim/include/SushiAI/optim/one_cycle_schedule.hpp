/**************************************************************************/
/* one_cycle_schedule.hpp                                                 */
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
 * @file one_cycle_schedule.hpp
 * @brief Declares the learning rate that rises to its base rate once and then decays.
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
         * @brief Holds the learning rate of every update: half a cosine up to the base rate,
         *        then half a cosine down to the final rate.
         *
         * Updates are numbered from 1; iteration 0 is the state before any update.
         */
        struct OneCycleSchedule
        {
            /** @brief Holds the highest rate of the cycle, reached at pct_start of the run. */
            double base_rate = 0.0;

            /** @brief Holds the iteration the cycle ends at; the final rate holds from it on. */
            std::int64_t total_iterations = 0;

            /** @brief Holds the share of total_iterations the rise takes, in (0, 1). */
            double pct_start = 0.3;

            /** @brief Holds what base_rate is divided by for the rate of iteration 0; 1 or more. */
            double div_factor = 25.0;

            /** @brief Holds what base_rate is divided by for the final rate; 1 or more. */
            double final_div_factor = 10000.0;

            /**
             * @brief Returns the learning rate of update @p iteration.
             * @param iteration Update number from 0; the first update passes 1.
             * @return Half a cosine from base_rate / div_factor to base_rate at the peak,
             *         pct_start * total_iterations, then half a cosine to
             *         base_rate / final_div_factor, kept from total_iterations on.
             * @pre validate_one_cycle_schedule succeeds; a negative iteration is fatal.
             */
            [[nodiscard]] double rate_at(std::int64_t iteration) const noexcept;

            /** @brief Returns the line a run prints for this schedule. */
            [[nodiscard]] std::string describe() const noexcept;
        };

        /**
         * @brief Checks that a schedule holds values rate_at can use.
         * @return Success, or InvalidDescription for a total that is not positive, a
         *         pct_start outside (0, 1), or a factor that is below 1 or not finite.
         */
        [[nodiscard]] Status validate_one_cycle_schedule(const OneCycleSchedule& schedule) noexcept;

    } // namespace Optim
} // namespace SushiAI
