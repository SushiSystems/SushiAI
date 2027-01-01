/**************************************************************************/
/* detection_decode.hpp                                                   */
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
 * @file detection_decode.hpp
 * @brief Declares the lowering rules that turn detection heads into boxes, scores and best rows.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <SushiAI/graph/lowering/rule.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Records the boxes of one level of an anchor-free head. */
        [[nodiscard]] Status lower_free_box_decode(const LoweringContext& context) noexcept;

        /** @brief Records the boxes, scores and best scores of one anchor slot, in one task. */
        [[nodiscard]] Status lower_anchor_decode(const LoweringContext& context) noexcept;

        /** @brief Records the choice of the largest values of each row. */
        [[nodiscard]] Status lower_top_rows(const LoweringContext& context) noexcept;

        /** @brief Pairs each detection decode with the row that lowers it. */
        inline constexpr std::array<LoweringEntry, 3> K_DETECTION_DECODE_LOWERINGS = {{
            {Ops::K_FREE_BOX_DECODE.id, &lower_free_box_decode},
            {Ops::K_ANCHOR_DECODE.id, &lower_anchor_decode},
            {Ops::K_TOP_ROWS.id, &lower_top_rows},
        }};
    } // namespace Graph
} // namespace SushiAI
