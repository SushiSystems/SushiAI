/**************************************************************************/
/* outline_bounds.hpp                                                     */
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
 * @file outline_bounds.hpp
 * @brief Declares the box around the vertices of a polygon or of an outline.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/vision/imaging/boxes.hpp>
#include <SushiAI/vision/imaging/polygon.hpp>

/** @brief Holds the units of the imaging module that no caller names. */
namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Returns the box around every vertex of a polygon; four zeros for none. */
    [[nodiscard]] PixelBox bounds_of(const Polygon& polygon) noexcept;

    /** @brief Returns the box around every vertex of an outline; four zeros for none. */
    [[nodiscard]] PixelBox bounds_of(const Outline& outline) noexcept;
} // namespace SushiAI::Vision::Imaging::Detail
