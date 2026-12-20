/**************************************************************************/
/* spike_guard.cpp                                                        */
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
 * @file spike_guard.cpp
 * @brief Follows the running moments of a loss and counts the spikes in a row.
 * @author Mustafa Garip
 */

#include <SushiAI/train/spike_guard.hpp>

#include <cmath>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Train
    {
        SpikeGuard::SpikeGuard(const SpikeGuardOptions& options) noexcept : options_(options)
        {

        }

        Result<SpikeGuard> SpikeGuard::make(const SpikeGuardOptions& options) noexcept
        {
            SA_FAIL_IF(!std::isfinite(options.sigma_threshold) || options.sigma_threshold <= 0.0,
                       StatusCode::InvalidDescription,
                       "'sigma_threshold' is {}, but it is the positive count of deviations a "
                       "spike exceeds",
                       options.sigma_threshold);
            SA_FAIL_IF(!(options.decay > 0.0 && options.decay < 1.0),
                       StatusCode::InvalidDescription,
                       "'decay' is {}, but the running moments keep a weight inside (0, 1)",
                       options.decay);
            SA_FAIL_IF(options.warmup_steps < 0, StatusCode::InvalidDescription,
                       "'warmup_steps' is {}, but it counts losses", options.warmup_steps);
            SA_FAIL_IF(options.max_consecutive < 1, StatusCode::InvalidDescription,
                       "'max_consecutive' is {}, but a run ends at one spike or more",
                       options.max_consecutive);

            return SpikeGuard(options);
        }

        LossVerdict SpikeGuard::observe(double loss) noexcept
        {
            const bool judged = healthy_ >= options_.warmup_steps && healthy_ > 0;
            const double limit = mean_ + options_.sigma_threshold * std::sqrt(variance_);

            if (!std::isfinite(loss) || (judged && loss > limit))
            {
                ++consecutive_;
                return LossVerdict::Spike;
            }

            consecutive_ = 0;

            if (healthy_ == 0)
            {
                mean_ = loss;
            }
            else
            {
                // The exponentially weighted mean and variance, updated from one difference.
                const double difference = loss - mean_;
                const double step = (1.0 - options_.decay) * difference;
                mean_ += step;
                variance_ = options_.decay * (variance_ + difference * step);
            }

            ++healthy_;
            return LossVerdict::Healthy;
        }

        bool SpikeGuard::should_stop() const noexcept
        {
            return consecutive_ >= options_.max_consecutive;
        }

        std::int64_t SpikeGuard::consecutive() const noexcept
        {
            return consecutive_;
        }

        double SpikeGuard::mean() const noexcept
        {
            return mean_;
        }

        double SpikeGuard::deviation() const noexcept
        {
            return std::sqrt(variance_);
        }
    } // namespace Train
} // namespace SushiAI
