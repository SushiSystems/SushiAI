/**************************************************************************/
/* compile_weight_adapter.cpp                                             */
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
 * @file compile_weight_adapter.cpp
 * @brief Checks at compile time that a weight adapter is an interface.
 * @author Mustafa Garip
 */

#include <type_traits>
#include <SushiAI/nn/weight_adapter.hpp>

namespace SushiAI
{
    namespace NN
    {
        static_assert(std::is_abstract_v<WeightAdapter>,
                      "a weight adapter is only reached through one of its kinds");
        static_assert(std::has_virtual_destructor_v<WeightAdapter>,
                      "a slot deletes an adapter through the interface");

    } // namespace NN
} // namespace SushiAI
