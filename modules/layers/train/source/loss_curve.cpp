/**************************************************************************/
/* loss_curve.cpp                                                         */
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
 * @file loss_curve.cpp
 * @brief Smooths the loss of a range test and reads the rate it suggests off its points.
 * @author Mustafa Garip
 */

#include <SushiAI/train/loss_curve.hpp>

#include <algorithm>
#include <cmath>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Holds the share of the lowest rate a run is started at. */
            constexpr double K_LOWEST_SHARE = 0.1;
        } // namespace

        LossSmoother::LossSmoother(double decay) noexcept : decay_(decay)
        {

        }

        double LossSmoother::add(double loss) noexcept
        {
            average_ = decay_ * average_ + (1.0 - decay_) * loss;
            remainder_ *= decay_;

            return average_ / (1.0 - remainder_);
        }

        std::size_t lowest_point(SushiRuntime::span<const SweepPoint> points) noexcept
        {
            SA_FATAL_IF(points.empty(), "The lowest point of a range test without points was "
                                        "asked for");

            std::size_t lowest = 0;

            for (std::size_t index = 1; index < points.size(); ++index)
            {
                if (points[index].smoothed < points[lowest].smoothed)
                    lowest = index;
            }

            return lowest;
        }

        std::optional<std::size_t> steepest_point(
            SushiRuntime::span<const SweepPoint> points) noexcept
        {
            if (points.empty())
                return std::nullopt;

            const std::size_t lowest = lowest_point(points);
            std::optional<std::size_t> steepest;
            double steepest_slope = 0.0;

            for (std::size_t index = 0; index < lowest; ++index)
            {
                const SweepPoint& from = points[index];
                const SweepPoint& to = points[index + 1];
                const double slope =
                    (to.smoothed - from.smoothed) / (std::log(to.rate) - std::log(from.rate));

                // A NaN slope compares false and is passed over.
                if (slope < steepest_slope)
                {
                    steepest = index;
                    steepest_slope = slope;
                }
            }

            return steepest;
        }

        Result<RateSuggestion> suggest_rate(SushiRuntime::span<const SweepPoint> points) noexcept
        {
            SA_FAIL_IF(points.size() < 3, StatusCode::InvalidDescription,
                       "A range test of {} step(s) suggests no rate; it needs three or more",
                       points.size());

            const std::optional<std::size_t> steepest = steepest_point(points);
            SA_FAIL_IF(!steepest.has_value(), StatusCode::InvalidDescription,
                       "The smoothed loss of the range test never fell below its first value "
                       "of {}, so no rate is suggested; start the test at a lower 'min_rate' "
                       "than {}",
                       points[0].smoothed, points[0].rate);

            RateSuggestion suggestion;
            suggestion.steepest_rate = points[*steepest].rate;
            suggestion.lowest_rate = points[lowest_point(points)].rate;
            suggestion.base_rate =
                std::min(suggestion.steepest_rate, K_LOWEST_SHARE * suggestion.lowest_rate);

            return suggestion;
        }
    } // namespace Train
} // namespace SushiAI
