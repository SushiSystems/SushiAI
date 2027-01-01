/**************************************************************************/
/* anchor_slot.cpp                                                        */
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
 * @file anchor_slot.cpp
 * @brief Implements the attributes an anchor decode node holds its AnchorSlot in.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/anchor_slot.hpp>

namespace SushiAI
{
    namespace Graph
    {
        Attributes anchor_slot_attributes(const AnchorSlot& slot) noexcept
        {
            Attributes attributes{};
            attributes.values[0] = static_cast<double>(slot.slot);
            attributes.values[1] = static_cast<double>(slot.coding);
            attributes.values[2] = slot.scale_xy;
            attributes.values[3] = slot.stride_x;
            attributes.values[4] = slot.stride_y;
            attributes.values[5] = slot.anchor_width;
            attributes.values[6] = slot.anchor_height;
            return attributes;
        }

        AnchorSlot read_anchor_slot(const Attributes& attributes) noexcept
        {
            AnchorSlot slot;
            slot.slot = static_cast<std::int64_t>(attributes.get(0));
            slot.coding = static_cast<AnchorCoding>(static_cast<std::uint8_t>(attributes.get(1)));
            slot.scale_xy = attributes.get(2);
            slot.stride_x = attributes.get(3);
            slot.stride_y = attributes.get(4);
            slot.anchor_width = attributes.get(5);
            slot.anchor_height = attributes.get(6);
            return slot;
        }
    } // namespace Graph
} // namespace SushiAI
