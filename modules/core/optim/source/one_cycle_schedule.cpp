/**************************************************************************/
/* one_cycle_schedule.cpp                                                 */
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
 * @file one_cycle_schedule.cpp
 * @brief Implements the rise and the decay of a OneCycleSchedule, and its check.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/one_cycle_schedule.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include "schedule_curves.hpp"

namespace SushiAI
{
    namespace Optim
    {
        double OneCycleSchedule::rate_at(std::int64_t iteration) const noexcept
        {
            SA_FATAL_IF(iteration < 0, "a schedule is read at iteration 0 or later; got {}",
                        iteration);

            const double final_rate = base_rate / final_div_factor;
            if (iteration >= total_iterations)
                return final_rate;

            // pct_start lies in (0, 1) and the total is positive, so 0 < peak < total.
            const double total = static_cast<double>(total_iterations);
            const double peak = pct_start * total;
            const double position = static_cast<double>(iteration);

            if (position <= peak)
            {
                const double initial_rate = base_rate / div_factor;
                return Detail::blend(base_rate, initial_rate,
                                     Detail::cosine_weight(position / peak));
            }

            const double progress = (position - peak) / (total - peak);
            return Detail::blend(final_rate, base_rate, Detail::cosine_weight(progress));
        }

        std::string OneCycleSchedule::describe() const noexcept
        {
            return SushiLog::format_text(
                "one cycle from {} to {} at {} of {} iterations, then to {}",
                SushiLog::general(base_rate / div_factor, 6), SushiLog::general(base_rate, 6),
                SushiLog::general(pct_start, 6), total_iterations,
                SushiLog::general(base_rate / final_div_factor, 6));
        }

        Status validate_one_cycle_schedule(const OneCycleSchedule& schedule) noexcept
        {
            SA_FAIL_IF(schedule.total_iterations <= 0, StatusCode::InvalidDescription,
                       "a cycle of {} iterations is not at least one iteration long",
                       schedule.total_iterations);

            // Each comparison is false for a NaN, which is refused with the values outside.
            SA_FAIL_IF(!(schedule.pct_start > 0.0 && schedule.pct_start < 1.0),
                       StatusCode::InvalidDescription,
                       "a pct_start of {} is not inside (0, 1)", schedule.pct_start);

            SA_FAIL_IF(!(schedule.div_factor >= 1.0) || !std::isfinite(schedule.div_factor),
                       StatusCode::InvalidDescription,
                       "a div_factor of {} is below 1 or not finite", schedule.div_factor);

            SA_FAIL_IF(!(schedule.final_div_factor >= 1.0)
                           || !std::isfinite(schedule.final_div_factor),
                       StatusCode::InvalidDescription,
                       "a final_div_factor of {} is below 1 or not finite",
                       schedule.final_div_factor);

            return Status();
        }

    } // namespace Optim
} // namespace SushiAI
