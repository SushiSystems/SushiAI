/**************************************************************************/
/* unit_layout.cpp                                                        */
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
 * @file unit_layout.cpp
 * @brief Implements the units of a parameter slot along its unit axis.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/unit_layout.hpp>

#include <cstddef>
#include <cstdint>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Returns the rank of the layer shape of @p slot. */
            [[nodiscard]] std::int32_t layer_rank(const ParameterSlot& slot) noexcept
            {
                return slot.original_shape.rank() != 0
                           ? slot.original_shape.rank()
                           : static_cast<std::int32_t>(slot.parameter.rank);
            }

            /** @brief Returns extent @p index of the layer shape of @p slot. */
            [[nodiscard]] std::int64_t layer_extent(const ParameterSlot& slot,
                                                    std::int32_t index) noexcept
            {
                return slot.original_shape.rank() != 0
                           ? slot.original_shape[index]
                           : slot.parameter.shape[static_cast<std::size_t>(index)];
            }
        } // namespace

        bool has_fan_axes(const ParameterSlot& slot) noexcept
        {
            return layer_rank(slot) >= 2;
        }

        Result<UnitLayout> unit_layout_of(const ParameterSlot& slot) noexcept
        {
            const std::size_t elements = static_cast<std::size_t>(slot.parameter.num_elements);
            if (!has_fan_axes(slot))
                return UnitLayout{1, elements, elements};

            const std::int32_t rank = layer_rank(slot);
            SA_FAIL_IF(slot.unit_axis < 0 || slot.unit_axis >= rank,
                       StatusCode::InvalidDescription,
                       "Parameter '{}' names unit axis {}, but its layer shape has {} axes",
                       slot.name, slot.unit_axis, rank);

            std::size_t total = 1;
            std::size_t inner = 1;
            for (std::int32_t index = 0; index < rank; ++index)
            {
                const std::int64_t extent = layer_extent(slot, index);
                SA_FAIL_IF(extent < 1, StatusCode::InvalidDescription,
                           "Parameter '{}' has an extent of {} on axis {} of its layer shape",
                           slot.name, extent, index);

                total *= static_cast<std::size_t>(extent);
                if (index > slot.unit_axis)
                    inner *= static_cast<std::size_t>(extent);
            }

            SA_FAIL_IF(total != elements, StatusCode::InvalidDescription,
                       "Parameter '{}' holds {} elements, but its layer shape holds {}",
                       slot.name, elements, total);

            const std::size_t units =
                static_cast<std::size_t>(layer_extent(slot, slot.unit_axis));
            return UnitLayout{units, inner, total / units};
        }
    } // namespace Optim
} // namespace SushiAI
