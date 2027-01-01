/**************************************************************************/
/* mish_value.hpp                                                         */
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
 * @file mish_value.hpp
 * @brief Defines Mish and its derivative in double precision for the host rules.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>

namespace SushiAI
{
    namespace Graph
    {
        namespace Detail
        {
            /** @brief Returns x * tanh(log(1 + exp(x))). */
            [[nodiscard]] inline double mish_value(double x) noexcept
            {
                return x * std::tanh(std::log1p(std::exp(x)));
            }

            /** @brief Returns the derivative of mish_value() at @p x. */
            [[nodiscard]] inline double mish_slope(double x) noexcept
            {
                const double tangent = std::tanh(std::log1p(std::exp(x)));
                return tangent + x * (1.0 - tangent * tangent) / (1.0 + std::exp(-x));
            }
        } // namespace Detail
    } // namespace Graph
} // namespace SushiAI
