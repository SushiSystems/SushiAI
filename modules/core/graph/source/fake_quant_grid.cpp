/**************************************************************************/
/* fake_quant_grid.cpp                                                    */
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
 * @file fake_quant_grid.cpp
 * @brief Writes and reads the grid of a fake quantisation node's attributes.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/fake_quant_grid.hpp>

namespace SushiAI
{
    namespace Graph
    {
        Attributes fake_quant_attributes(const FakeQuantGrid& grid) noexcept
        {
            Attributes attributes{};
            attributes.values[0] = grid.q_min;
            attributes.values[1] = grid.q_max;
            attributes.values[2] = grid.zero_point;
            attributes.values[3] = static_cast<double>(grid.axis);
            attributes.values[4] = grid.gradient_scale;
            return attributes;
        }

        FakeQuantGrid read_fake_quant_grid(const Attributes& attributes) noexcept
        {
            FakeQuantGrid grid;
            grid.q_min = static_cast<std::int32_t>(attributes.get(0));
            grid.q_max = static_cast<std::int32_t>(attributes.get(1));
            grid.zero_point = static_cast<std::int32_t>(attributes.get(2));
            grid.axis = static_cast<QuantAxis>(static_cast<std::uint8_t>(attributes.get(3)));
            grid.gradient_scale = attributes.get(4);
            return grid;
        }
    } // namespace Graph
} // namespace SushiAI
