/**************************************************************************/
/* cosine_restarts_schedule.cpp                                           */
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
 * @file cosine_restarts_schedule.cpp
 * @brief Implements the warm-up and the cycles of a CosineRestartsSchedule, and its check.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/cosine_restarts_schedule.hpp>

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
        double CosineRestartsSchedule::rate_at(std::int64_t iteration) const noexcept
        {
            SA_FATAL_IF(iteration < 0, "a schedule is read at iteration 0 or later; got {}",
                        iteration);

            if (iteration < warmup_iterations)
                return Detail::warmup_rate(base_rate, iteration, warmup_iterations);

            double position = static_cast<double>(iteration - warmup_iterations);
            double length = static_cast<double>(first_cycle_iterations);

            if (cycle_multiplier == 1)
                return Detail::blend(final_rate, base_rate,
                                     Detail::cosine_weight(std::fmod(position, length) / length));

            // The length at least doubles each turn, so the position falls below it.
            const double multiplier = static_cast<double>(cycle_multiplier);
            while (position >= length)
            {
                position -= length;
                length *= multiplier;
            }

            return Detail::blend(final_rate, base_rate, Detail::cosine_weight(position / length));
        }

        std::string CosineRestartsSchedule::describe() const noexcept
        {
            return SushiLog::format_text(
                "scheduled from {}, {} warm-up iterations, cosine to {} in cycles of {} "
                "iterations times {}",
                SushiLog::general(base_rate, 6), warmup_iterations,
                SushiLog::general(final_rate, 6), first_cycle_iterations, cycle_multiplier);
        }

        Status validate_cosine_restarts_schedule(const CosineRestartsSchedule& schedule) noexcept
        {
            SA_TRY(Detail::check_warmup(schedule.warmup_iterations));

            SA_FAIL_IF(schedule.first_cycle_iterations <= 0, StatusCode::InvalidDescription,
                       "a first cycle of {} iterations is not at least one iteration long",
                       schedule.first_cycle_iterations);

            SA_FAIL_IF(schedule.cycle_multiplier < 1, StatusCode::InvalidDescription,
                       "a cycle multiplier of {} is below 1", schedule.cycle_multiplier);

            return Detail::check_final_rate(schedule.final_rate, schedule.base_rate,
                                            "cosine_restarts");
        }

    } // namespace Optim
} // namespace SushiAI
