/**************************************************************************/
/* wsd_schedule.cpp                                                       */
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
 * @file wsd_schedule.cpp
 * @brief Implements the warm-up, the stable stretch and the decay of a WSDSchedule.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/wsd_schedule.hpp>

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
        namespace
        {
            /** @brief Returns the weight @p shape gives base_rate at @p progress of the decay. */
            [[nodiscard]] double decay_weight(DecayShape shape, double progress) noexcept
            {
                switch (shape)
                {
                    case DecayShape::Linear: return 1.0 - progress;
                    case DecayShape::Cosine: return Detail::cosine_weight(progress);
                    case DecayShape::Sqrt: return 1.0 - std::sqrt(progress);
                }
                return 0.0;
            }
        } // namespace

        const char* decay_shape_name(DecayShape shape) noexcept
        {
            switch (shape)
            {
                case DecayShape::Linear: return "linear";
                case DecayShape::Cosine: return "cosine";
                case DecayShape::Sqrt: return "sqrt";
            }
            return "unknown";
        }

        double WSDSchedule::rate_at(std::int64_t iteration) const noexcept
        {
            SA_FATAL_IF(iteration < 0, "a schedule is read at iteration 0 or later; got {}",
                        iteration);

            if (iteration < warmup_iterations)
                return Detail::warmup_rate(base_rate, iteration, warmup_iterations);

            // Each length is subtracted in turn, so no sum of the three lengths is formed.
            const std::int64_t stable = iteration - warmup_iterations;
            if (stable < stable_iterations)
                return base_rate;

            const std::int64_t decayed = stable - stable_iterations;
            if (decayed >= decay_iterations)
                return final_rate;

            const double progress = Detail::progress_of(decayed, decay_iterations);
            return Detail::blend(final_rate, base_rate, decay_weight(decay_shape, progress));
        }

        std::string WSDSchedule::describe() const noexcept
        {
            return SushiLog::format_text(
                "scheduled from {}, {} warm-up iterations, {} stable, {} decay to {} over {}",
                SushiLog::general(base_rate, 6), warmup_iterations, stable_iterations,
                decay_shape_name(decay_shape), SushiLog::general(final_rate, 6),
                decay_iterations);
        }

        Status validate_wsd_schedule(const WSDSchedule& schedule) noexcept
        {
            SA_TRY(Detail::check_warmup(schedule.warmup_iterations));

            SA_FAIL_IF(schedule.stable_iterations < 0, StatusCode::InvalidDescription,
                       "a stable stretch of {} iterations is negative",
                       schedule.stable_iterations);

            SA_FAIL_IF(schedule.decay_iterations <= 0, StatusCode::InvalidDescription,
                       "a decay of {} iterations is not at least one iteration long",
                       schedule.decay_iterations);

            return Detail::check_final_rate(schedule.final_rate, schedule.base_rate, "wsd");
        }

    } // namespace Optim
} // namespace SushiAI
