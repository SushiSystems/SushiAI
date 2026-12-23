/**************************************************************************/
/* fake_quant_grid.hpp                                                    */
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
 * @file fake_quant_grid.hpp
 * @brief Declares the integer grid a fake quantisation rounds onto.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/graph/ir.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Names the entries that share one scale of a fake quantisation. */
        enum class QuantAxis : std::uint8_t
        {
            PerTensor, /**< One scale for the whole tensor. */
            Leading,   /**< One scale per index of the first axis. */
            Trailing,  /**< One scale per index of the last axis. */
        };

        /**
         * @brief The grid x' = s (clamp(round(x / s) + z, q_min, q_max) - z), rounding ties to
         *        even.
         */
        struct FakeQuantGrid
        {
            std::int32_t q_min = -128;               /**< The lowest integer. */
            std::int32_t q_max = 127;                /**< The highest integer. */
            std::int32_t zero_point = 0;             /**< The integer that stands for zero. */
            QuantAxis axis = QuantAxis::PerTensor;   /**< The entries that share a scale. */
            double gradient_scale = 1.0;             /**< Multiplies the scale's gradient. */
        };

        /** @brief Returns @p grid as the attributes of a fake quantisation node. */
        [[nodiscard]] Attributes fake_quant_attributes(const FakeQuantGrid& grid) noexcept;

        /** @brief Returns the grid the attributes of a fake quantisation node hold. */
        [[nodiscard]] FakeQuantGrid read_fake_quant_grid(const Attributes& attributes) noexcept;

    } // namespace Graph
} // namespace SushiAI
