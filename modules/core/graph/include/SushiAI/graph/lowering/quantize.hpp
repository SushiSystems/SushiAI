/**************************************************************************/
/* quantize.hpp                                                           */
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
 * @file quantize.hpp
 * @brief Declares the lowering rows of the fake quantisation operations.
 * @author Mustafa Garip
 */

#pragma once

#include <array>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/lowering/rule.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Records the value, the mask or the step term of a fake quantisation. */
        [[nodiscard]] Status lower_fake_quantize(const LoweringContext& context) noexcept;

        /** @brief Pairs the fake quantisation operations with the row that lowers them. */
        inline constexpr std::array<LoweringEntry, 3> K_QUANTIZE_LOWERINGS = {{
            {Ops::K_FAKE_QUANTIZE.id, &lower_fake_quantize},
            {Ops::K_FAKE_QUANTIZE_MASK.id, &lower_fake_quantize},
            {Ops::K_FAKE_QUANTIZE_STEP.id, &lower_fake_quantize},
        }};
    } // namespace Graph
} // namespace SushiAI
