/**************************************************************************/
/* inverse_sqrt_schedule.cpp                                              */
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
 * @file inverse_sqrt_schedule.cpp
 * @brief Implements the warm-up and the fall of an InverseSqrtSchedule, and its check.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/inverse_sqrt_schedule.hpp>

#include <algorithm>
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
        double InverseSqrtSchedule::rate_at(std::int64_t iteration) const noexcept
        {
            SA_FATAL_IF(iteration < 0, "a schedule is read at iteration 0 or later; got {}",
                        iteration);

            if (iteration < warmup_iterations)
                return Detail::warmup_rate(base_rate, iteration, warmup_iterations);

            // The warm-up is at least 1 long, so the iteration is positive here.
            const double ratio =
                static_cast<double>(warmup_iterations) / static_cast<double>(iteration);

            return std::max(final_rate, base_rate * std::sqrt(ratio));
        }

        std::string InverseSqrtSchedule::describe() const noexcept
        {
            return SushiLog::format_text(
                "scheduled from {}, {} warm-up iterations, inverse square root down to {}",
                SushiLog::general(base_rate, 6), warmup_iterations,
                SushiLog::general(final_rate, 6));
        }

        Status validate_inverse_sqrt_schedule(const InverseSqrtSchedule& schedule) noexcept
        {
            SA_FAIL_IF(schedule.warmup_iterations <= 0, StatusCode::InvalidDescription,
                       "a warm-up of {} iterations is not at least one iteration long; the "
                       "fall is scaled from its length",
                       schedule.warmup_iterations);

            return Detail::check_final_rate(schedule.final_rate, schedule.base_rate,
                                            "inverse_sqrt");
        }

    } // namespace Optim
} // namespace SushiAI
