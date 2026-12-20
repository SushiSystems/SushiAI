/**************************************************************************/
/* compile_stop_request.cpp                                               */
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
 * @file compile_stop_request.cpp
 * @brief Checks at compile time that StopRequest is an interface with no state of its own.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/compile_stop_request.md
 */

#include <type_traits>

#include "stop_request.hpp"

static_assert(std::is_abstract_v<SushiAI::Apps::StopRequest>,
              "a stop request is asked through an interface");
static_assert(std::has_virtual_destructor_v<SushiAI::Apps::StopRequest>,
              "a stop request is destroyed through its interface");
static_assert(noexcept(std::declval<const SushiAI::Apps::StopRequest&>().is_requested()),
              "the question is asked in a loop that handles no exception");
