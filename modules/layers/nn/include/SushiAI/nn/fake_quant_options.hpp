/**************************************************************************/
/* fake_quant_options.hpp                                                 */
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
 * @file fake_quant_options.hpp
 * @brief Declares the numbers a fake quantised layer is built from.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace NN
    {
        /** @brief The grids a fake quantised layer rounds its weight and input onto. */
        struct FakeQuantOptions
        {
            std::int32_t weight_bits = 8;       /**< @brief The weight's bits, 2 to 8. */
            std::int32_t activation_bits = 8;   /**< @brief The input's bits; 0 leaves it. */
            bool per_channel = true;            /**< @brief One weight scale per output. */
            bool symmetric_activations = true;  /**< @brief Signed input grid around zero. */
            bool learn_scale = false;           /**< @brief Trains the scales (LSQ). */
        };

        /**
         * @brief Checks that @p options can build a fake quantised layer.
         * @return InvalidDescription for bits outside 2 to 8, activation bits of 0 aside.
         */
        [[nodiscard]] Status check_fake_quant_options(const FakeQuantOptions& options) noexcept;

    } // namespace NN
} // namespace SushiAI
