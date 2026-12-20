/**************************************************************************/
/* metric_goal.hpp                                                        */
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
 * @file metric_goal.hpp
 * @brief Declares which way a watched metric gets better, and the test for a better value.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>

#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names which way a watched metric gets better. */
        enum class MetricGoal : std::uint8_t
        {
            Minimise, /**< A smaller value is better, as for a loss. */
            Maximise, /**< A larger value is better, as for an accuracy. */
        };

        /**
         * @brief Returns the goal a training file names.
         * @param text "min" or "max".
         * @return The goal, or InvalidDescription naming @p text and both spellings.
         */
        [[nodiscard]] Result<MetricGoal> parse_metric_goal(std::string_view text) noexcept;

        /**
         * @brief Returns whether @p candidate is better than @p best by more than @p min_delta.
         * @param min_delta Not negative.
         * @return False for a candidate that is not finite; true for a finite candidate
         *         against a best that is not finite.
         */
        [[nodiscard]] bool improves(MetricGoal goal, double candidate, double best,
                                    double min_delta) noexcept;
    } // namespace Train
} // namespace SushiAI
