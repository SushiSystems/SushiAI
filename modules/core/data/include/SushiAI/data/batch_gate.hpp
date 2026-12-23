/**************************************************************************/
/* batch_gate.hpp                                                         */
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
 * @file batch_gate.hpp
 * @brief Declares when a batch transform may act.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiAI
{
    namespace Data
    {
        /** @brief Holds the probability and the epochs a transform acts in. */
        struct BatchGate
        {
            float probability = 1.0f;      /**< Chance per batch, in [0, 1]. */
            std::int64_t start_epoch = 0;  /**< First epoch it acts in. */
            std::int64_t close_epochs = 0; /**< Last epochs of the run it does not. */
        };
    } // namespace Data
} // namespace SushiAI
