/**************************************************************************/
/* channel_importance.hpp                                                 */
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
 * @file channel_importance.hpp
 * @brief Declares the scores that rank the output channels of a weight.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Returns the Euclidean norm of each of @p channels equal slices of @p weight
         *        along its first axis.
         * @pre @p channels divides the size of @p weight.
         */
        [[nodiscard]] std::vector<double> magnitude_scores(const std::vector<double>& weight,
                                                           std::int64_t channels);

        /**
         * @brief Adds |sum of w g| of each slice to @p scores, the Taylor estimate of what
         *        dropping the channel changes the loss by (Molchanov et al.).
         * @pre @p gradient holds as many values as @p weight and scores.size() divides them.
         */
        void add_taylor_scores(const std::vector<double>& weight,
                               const std::vector<double>& gradient, std::vector<double>& scores);

    } // namespace Train
} // namespace SushiAI
