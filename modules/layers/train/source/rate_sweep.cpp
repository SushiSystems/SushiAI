/**************************************************************************/
/* rate_sweep.cpp                                                         */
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
 * @file rate_sweep.cpp
 * @brief Checks the options of a range test and computes the rate of each of its steps.
 * @author Mustafa Garip
 */

#include <SushiAI/train/rate_sweep.hpp>

#include <cmath>

#include <SushiLog/text/text_format.hpp>

namespace SushiAI
{
    namespace Train
    {
        Status check_rate_sweep(const RateSweepOptions& options) noexcept
        {
            SA_FAIL_IF(!std::isfinite(options.min_rate) || options.min_rate <= 0.0,
                       StatusCode::InvalidDescription,
                       "'min_rate' is {}, but a range test starts at a positive rate",
                       options.min_rate);
            SA_FAIL_IF(!std::isfinite(options.max_rate) || options.max_rate <= options.min_rate,
                       StatusCode::InvalidDescription,
                       "'max_rate' is {}, but a range test ends above its 'min_rate' of {}",
                       options.max_rate, options.min_rate);
            SA_FAIL_IF(options.steps < 2, StatusCode::InvalidDescription,
                       "'steps' is {}, but a range test takes at least two steps",
                       options.steps);
            SA_FAIL_IF(!(options.smoothing >= 0.0 && options.smoothing < 1.0),
                       StatusCode::InvalidDescription,
                       "'smoothing' is {}, but the smoothed loss keeps a weight inside [0, 1)",
                       options.smoothing);
            SA_FAIL_IF(!std::isfinite(options.stop_factor) || options.stop_factor <= 1.0,
                       StatusCode::InvalidDescription,
                       "'stop_factor' is {}, but a range test ends at a loss above its lowest, "
                       "so the factor exceeds 1",
                       options.stop_factor);

            return Status();
        }

        double sweep_rate_at(const RateSweepOptions& options, std::int64_t step) noexcept
        {
            SA_FATAL_IF(step < 0 || step >= options.steps,
                        "A range test of {} steps was asked for the rate of step {}",
                        options.steps, step);

            if (step == 0)
                return options.min_rate;

            if (step == options.steps - 1)
                return options.max_rate;

            const double share =
                static_cast<double>(step) / static_cast<double>(options.steps - 1);

            return options.min_rate * std::pow(options.max_rate / options.min_rate, share);
        }
    } // namespace Train
} // namespace SushiAI
