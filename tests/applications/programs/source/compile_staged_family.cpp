/**************************************************************************/
/* compile_staged_family.cpp                                              */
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
 * @file compile_staged_family.cpp
 * @brief Checks at compile time that StagedFamily is a DetectionFamily a family completes.
 * @author Mustafa Garip
 */

#include <type_traits>

#include "staged_family.hpp"

using namespace SushiAI;

static_assert(std::is_base_of<Apps::DetectionFamily, Apps::StagedFamily>::value,
              "a StagedFamily is a DetectionFamily");
static_assert(std::is_abstract<Apps::StagedFamily>::value,
              "a StagedFamily leaves the run's subject, batch and progress line to its family");
