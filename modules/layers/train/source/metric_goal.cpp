/**************************************************************************/
/* metric_goal.cpp                                                        */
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
 * @file metric_goal.cpp
 * @brief Reads a metric goal from its spelling and compares two values under one.
 * @author Mustafa Garip
 */

#include <SushiAI/train/metric_goal.hpp>

#include <cmath>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Train
    {
        Result<MetricGoal> parse_metric_goal(std::string_view text) noexcept
        {
            if (text == "min")
                return MetricGoal::Minimise;

            SA_FAIL_IF(text != "max", StatusCode::InvalidDescription,
                       "'{}' is no direction of a metric; write 'min' for one that gets better "
                       "as it falls or 'max' for one that gets better as it rises",
                       text);

            return MetricGoal::Maximise;
        }

        bool improves(MetricGoal goal, double candidate, double best, double min_delta) noexcept
        {
            if (!std::isfinite(candidate))
                return false;

            if (!std::isfinite(best))
                return true;

            if (goal == MetricGoal::Minimise)
                return candidate < best - min_delta;

            return candidate > best + min_delta;
        }
    } // namespace Train
} // namespace SushiAI
