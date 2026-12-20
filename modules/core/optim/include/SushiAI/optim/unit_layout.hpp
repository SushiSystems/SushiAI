/**************************************************************************/
/* unit_layout.hpp                                                        */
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
 * @file unit_layout.hpp
 * @brief Declares UnitLayout, how the elements of a parameter fall into its output units.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/parameter_slot.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @struct UnitLayout
         * @brief Names the units of a row-major tensor along one axis of its layer shape.
         */
        struct UnitLayout
        {
            /** @brief The extent of the unit axis; one for a slot that has no fan axis. */
            std::size_t units = 1;

            /** @brief The number of elements behind each index of the unit axis. */
            std::size_t inner = 1;

            /** @brief The number of elements of one unit. */
            std::size_t fan = 1;
        };

        /** @brief Reports whether the layer shape of @p slot has a rank of two or more. */
        [[nodiscard]] bool has_fan_axes(const ParameterSlot& slot) noexcept;

        /**
         * @brief Returns the units of @p slot along ParameterSlot::unit_axis.
         * @return The layout, one unit over every element for a slot with no fan axis; or
         *         InvalidDescription for an axis the layer shape does not have, for an extent
         *         below one, and for a layer shape that does not hold the parameter's elements.
         */
        [[nodiscard]] Result<UnitLayout> unit_layout_of(const ParameterSlot& slot) noexcept;
    } // namespace Optim
} // namespace SushiAI
