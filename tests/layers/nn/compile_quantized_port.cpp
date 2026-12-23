/**************************************************************************/
/* compile_quantized_port.cpp                                             */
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
 * @file compile_quantized_port.cpp
 * @brief Checks that an unfilled quantised port names no value and no adapter.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/quantized_port.hpp>

static_assert(SushiAI::NN::QuantizedPort{}.input == SushiAI::Graph::K_NO_VALUE,
              "a port names no input until a layer fills it");
static_assert(SushiAI::NN::QuantizedPort{}.adapter == nullptr,
              "a port names no adapter until a layer fills it");
