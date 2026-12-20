/**************************************************************************/
/* cosine_schedule.cpp                                                    */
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
 * @file cosine_schedule.cpp
 * @brief Implements the warm-up and the cosine decay of a CosineSchedule, and its check.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/cosine_schedule.hpp>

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
        double CosineSchedule::rate_at(std::int64_t iteration) const noexcept
        {
            SA_FATAL_IF(iteration < 0, "a schedule is read at iteration 0 or later; got {}",
                        iteration);

            if (iteration < warmup_iterations)
                return Detail::warmup_rate(base_rate, iteration, warmup_iterations);

            if (iteration >= total_iterations)
                return final_rate;

            // warmup_iterations <= iteration < total_iterations, so the divisor is positive.
            const double progress = Detail::progress_of(iteration - warmup_iterations,
                                                        total_iterations - warmup_iterations);

            return Detail::blend(final_rate, base_rate, Detail::cosine_weight(progress));
        }

        std::string CosineSchedule::describe() const noexcept
        {
            return SushiLog::format_text(
                "scheduled from {}, {} warm-up iterations, cosine to {} at iteration {}",
                SushiLog::general(base_rate, 6), warmup_iterations,
                SushiLog::general(final_rate, 6), total_iterations);
        }

        Status validate_cosine_schedule(const CosineSchedule& schedule) noexcept
        {
            SA_TRY(Detail::check_warmup(schedule.warmup_iterations));

            SA_FAIL_IF(schedule.total_iterations < schedule.warmup_iterations,
                       StatusCode::InvalidDescription,
                       "a decay that ends at iteration {} ends before the warm-up of {} "
                       "iterations does",
                       schedule.total_iterations, schedule.warmup_iterations);

            return Detail::check_final_rate(schedule.final_rate, schedule.base_rate, "cosine");
        }

    } // namespace Optim
} // namespace SushiAI
