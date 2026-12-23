/**************************************************************************/
/* gaussian_kernel.cpp                                                    */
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
 * @file gaussian_kernel.cpp
 * @brief Implements the normalised Gaussian kernel.
 * @author Mustafa Garip
 */

#include "gaussian_kernel.hpp"

#include <cmath>

namespace SushiAI::Vision::Imaging::Detail
{
    void gaussian_kernel(float sigma, std::vector<float>& weights)
    {
        const int radius = static_cast<int>(std::ceil(3.0f * sigma));
        weights.resize(static_cast<std::size_t>(2 * radius + 1));
        float total = 0.0f;

        for (int k = -radius; k <= radius; ++k)
        {
            const float value = std::exp(-0.5f * (k * k) / (sigma * sigma));
            weights[static_cast<std::size_t>(k + radius)] = value;
            total += value;
        }

        for (float& value : weights)
            value /= total;
    }
} // namespace SushiAI::Vision::Imaging::Detail
