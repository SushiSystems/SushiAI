/**************************************************************************/
/* anchor_slot.hpp                                                        */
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
 * @file anchor_slot.hpp
 * @brief Declares AnchorSlot, how the decode of an anchor slot is stated on its graph node.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/graph/ir.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Names how the entries of an anchor slot encode a box and its scores. */
        enum class AnchorCoding : std::uint8_t
        {
            Logistic,        /**< Logits; a side is the exponential of its entry. */
            SquaredLogistic, /**< Logits; a side is twice its logistic, squared. */
            Activated,       /**< Entries in (0, 1); a side is its square times four. */
            Offset,          /**< Plain offsets and exponential sides; the scores are logits. */
        };

        /** @brief Places one anchor slot of a head in the pixels of the network input. */
        struct AnchorSlot
        {
            std::int64_t slot = 0;                        /**< The slot among those of a cell. */
            AnchorCoding coding = AnchorCoding::Logistic; /**< How the entries are read. */
            double scale_xy = 1.0;                        /**< Stretch of an offset about 0.5. */
            double stride_x = 1.0;      /**< Pixels of a cell along the columns. */
            double stride_y = 1.0;      /**< Pixels of a cell along the rows. */
            double anchor_width = 1.0;  /**< Width of the anchor in pixels. */
            double anchor_height = 1.0; /**< Height of the anchor in pixels. */
        };

        /** @brief Holds what K_ANCHOR_DECODE yields, one row per cell of the batch. */
        struct AnchorDetections
        {
            ValueID boxes = K_NO_VALUE;  /**< `[R, 4]` centre x, centre y, width, height. */
            ValueID scores = K_NO_VALUE; /**< `[R, C]` objectness times class. */
            ValueID best = K_NO_VALUE;   /**< `[R]` the largest score of each row. */
        };

        /** @brief Returns @p slot as the attributes of an anchor decode node. */
        [[nodiscard]] Attributes anchor_slot_attributes(const AnchorSlot& slot) noexcept;

        /** @brief Returns the slot the attributes of an anchor decode node hold. */
        [[nodiscard]] AnchorSlot read_anchor_slot(const Attributes& attributes) noexcept;

    } // namespace Graph
} // namespace SushiAI
