/**************************************************************************/
/* footprint_remedies.hpp                                                 */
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
 * @file footprint_remedies.hpp
 * @brief Declares what a training file may change to make its run hold fewer bytes.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#pragma once

#include <string>
#include <vector>

#include <SushiAI/config/train_config.hpp>

#include "run_footprint.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @brief Lists the changes to @p spec that lower @p footprint, one sentence each.
         * @return The remedies that apply, in the order of their table; empty when none does.
         */
        [[nodiscard]] std::vector<std::string> suggest_remedies(const RunFootprint& footprint,
                                                                const Config::TrainSpec& spec);
    } // namespace Apps
} // namespace SushiAI
