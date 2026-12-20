/**************************************************************************/
/* schedule_curves.hpp                                                    */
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
 * @file schedule_curves.hpp
 * @brief Defines the pieces of a rate curve and the checks that several schedules share.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <string_view>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace Detail
        {
            /** @brief Holds pi, the argument at which the cosine of a decay reaches -1. */
            inline constexpr double K_PI = 3.14159265358979323846;

            /**
             * @brief Returns the rate of a linear warm-up at @p iteration.
             * @pre 0 <= @p iteration < @p warmup_iterations.
             */
            [[nodiscard]] inline double warmup_rate(double base_rate, std::int64_t iteration,
                                                    std::int64_t warmup_iterations) noexcept
            {
                const double fraction =
                    static_cast<double>(iteration) / static_cast<double>(warmup_iterations);
                return base_rate * fraction;
            }

            /**
             * @brief Returns the share of a span of @p length iterations that @p elapsed covers.
             * @pre @p length is positive.
             */
            [[nodiscard]] inline double progress_of(std::int64_t elapsed,
                                                    std::int64_t length) noexcept
            {
                return static_cast<double>(elapsed) / static_cast<double>(length);
            }

            /** @brief Returns the weight of half a cosine at @p progress: 1 at 0 and 0 at 1. */
            [[nodiscard]] inline double cosine_weight(double progress) noexcept
            {
                return 0.5 * (1.0 + std::cos(K_PI * progress));
            }

            /** @brief Returns the rate between @p final_rate, at weight 0, and @p base_rate. */
            [[nodiscard]] inline double blend(double final_rate, double base_rate,
                                              double weight) noexcept
            {
                return final_rate + (base_rate - final_rate) * weight;
            }

            /** @brief Returns InvalidDescription for a warm-up of a negative length. */
            [[nodiscard]] inline Status check_warmup(std::int64_t warmup_iterations) noexcept
            {
                SA_FAIL_IF(warmup_iterations < 0, StatusCode::InvalidDescription,
                           "a warm-up of {} iterations is negative", warmup_iterations);
                return Status();
            }

            /**
             * @brief Checks the rate a decay ends at.
             * @param kind Names the schedule in the refusal, "cosine".
             * @return InvalidDescription for a final rate that is negative, not a number or
             *         above @p base_rate.
             */
            [[nodiscard]] inline Status check_final_rate(double final_rate, double base_rate,
                                                         std::string_view kind) noexcept
            {
                // The comparison is false for a NaN, which is refused with the negative rates.
                SA_FAIL_IF(!(final_rate >= 0.0), StatusCode::InvalidDescription,
                           "a final rate of {} is negative or not a number", final_rate);

                SA_FAIL_IF(final_rate > base_rate, StatusCode::InvalidDescription,
                           "a final rate of {} is above the base rate of {}; the {} schedule "
                           "decays",
                           final_rate, base_rate, kind);
                return Status();
            }

        } // namespace Detail
    } // namespace Optim
} // namespace SushiAI
