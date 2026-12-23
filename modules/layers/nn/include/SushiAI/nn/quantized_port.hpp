/**************************************************************************/
/* quantized_port.hpp                                                     */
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
 * @file quantized_port.hpp
 * @brief Declares what a fake quantised layer reports to a calibrating trace.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <SushiAI/graph/ir.hpp>

namespace SushiAI
{
    namespace NN
    {
        class FakeQuantAdapter;

        /** @brief One quantised layer of a calibrating trace. */
        struct QuantizedPort
        {
            Graph::ValueID input = Graph::K_NO_VALUE;  /**< @brief The layer's input. */
            Graph::ValueID weight = Graph::K_NO_VALUE; /**< @brief Its weight leaf. */
            FakeQuantAdapter* adapter = nullptr;       /**< @brief Holds the layer's scales. */
        };

        /** @brief The quantised layers of a calibrating trace, in trace order. */
        using QuantizedPortList = std::vector<QuantizedPort>;

    } // namespace NN
} // namespace SushiAI
