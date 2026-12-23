/**************************************************************************/
/* channel_importance.cpp                                                 */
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
 * @file channel_importance.cpp
 * @brief Implements the magnitude and Taylor channel scores.
 * @author Mustafa Garip
 */

#include <SushiAI/train/channel_importance.hpp>

#include <cmath>
#include <cstddef>

namespace SushiAI
{
    namespace Train
    {
        std::vector<double> magnitude_scores(const std::vector<double>& weight,
                                             std::int64_t channels)
        {
            const std::size_t width = weight.size() / static_cast<std::size_t>(channels);
            std::vector<double> scores(static_cast<std::size_t>(channels), 0.0);
            for (std::size_t channel = 0; channel < scores.size(); ++channel)
            {
                double squares = 0.0;
                for (std::size_t i = channel * width; i < (channel + 1) * width; ++i)
                    squares += weight[i] * weight[i];
                scores[channel] = std::sqrt(squares);
            }

            return scores;
        }

        void add_taylor_scores(const std::vector<double>& weight,
                               const std::vector<double>& gradient, std::vector<double>& scores)
        {
            const std::size_t width = weight.size() / scores.size();
            for (std::size_t channel = 0; channel < scores.size(); ++channel)
            {
                double change = 0.0;
                for (std::size_t i = channel * width; i < (channel + 1) * width; ++i)
                    change += weight[i] * gradient[i];
                scores[channel] += std::abs(change);
            }
        }

    } // namespace Train
} // namespace SushiAI
