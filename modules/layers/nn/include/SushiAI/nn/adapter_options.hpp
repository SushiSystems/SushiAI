/**************************************************************************/
/* adapter_options.hpp                                                    */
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
 * @file adapter_options.hpp
 * @brief Declares the numbers a weight adapter is built from.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace NN
    {
        /** @brief The numbers an attached weight adapter is built from. */
        struct AdapterOptions
        {
            std::int64_t rank = 8;        /**< @brief The width of the low-rank path. */
            double alpha = 8.0;           /**< @brief The numerator of the path's scale. */
            bool rank_stabilized = false; /**< @brief Divides alpha by the root of the rank. */
            double dropout = 0.0;         /**< @brief The drop rate of the path's input. */

            /** @brief Returns alpha / rank, or alpha / sqrt(rank) when rank stabilised. */
            [[nodiscard]] double scale() const noexcept;
        };

        /**
         * @brief Checks that @p options can build an adapter.
         * @return InvalidDescription for a rank below 1, a non-positive alpha or a drop rate
         *         outside [0, 1).
         */
        [[nodiscard]] Status check_adapter_options(const AdapterOptions& options) noexcept;

    } // namespace NN
} // namespace SushiAI
