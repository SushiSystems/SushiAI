/**************************************************************************/
/* warp.cpp                                                               */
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
 * @file warp.cpp
 * @brief Implements the product and the inverse of 3x3 projective matrices.
 * @author Mustafa Garip
 */

#include "warp.hpp"

namespace SushiAI::Vision::Imaging::Detail
{
    Matrix3 multiply3(const Matrix3& a, const Matrix3& b) noexcept
    {
        Matrix3 c{};
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                c[row * 3 + column] = a[row * 3] * b[column] + a[row * 3 + 1] * b[3 + column] +
                                      a[row * 3 + 2] * b[6 + column];
            }
        }

        return c;
    }

    bool invert3(const Matrix3& m, Matrix3& inverse) noexcept
    {
        const float a = m[4] * m[8] - m[5] * m[7];
        const float b = m[5] * m[6] - m[3] * m[8];
        const float c = m[3] * m[7] - m[4] * m[6];
        const float determinant = m[0] * a + m[1] * b + m[2] * c;

        if (!(std::fabs(determinant) > 1e-12f) || !std::isfinite(determinant))
            return false;

        const float scale = 1.0f / determinant;
        inverse = Matrix3{a * scale,
                          (m[2] * m[7] - m[1] * m[8]) * scale,
                          (m[1] * m[5] - m[2] * m[4]) * scale,
                          b * scale,
                          (m[0] * m[8] - m[2] * m[6]) * scale,
                          (m[2] * m[3] - m[0] * m[5]) * scale,
                          c * scale,
                          (m[1] * m[6] - m[0] * m[7]) * scale,
                          (m[0] * m[4] - m[1] * m[3]) * scale};
        return true;
    }
} // namespace SushiAI::Vision::Imaging::Detail
