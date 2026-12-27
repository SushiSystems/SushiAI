/**************************************************************************/
/* rounding.hpp                                                           */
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
 * @file rounding.hpp
 * @brief Declares the rounding that turns a real value into a pixel count, a step or a byte.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>

/** @brief Holds the units of the imaging module that no caller names. */
namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Returns the nearest whole number, a half upwards: 2.5 gives 3 and -2.5 gives -2. */
    [[nodiscard]] inline double round_half_up(double value) noexcept
    {
        return std::floor(value + 0.5);
    }
} // namespace SushiAI::Vision::Imaging::Detail
