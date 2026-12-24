/**************************************************************************/
/* omitted_entries.cpp                                                    */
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
 * @file omitted_entries.cpp
 * @brief Implements the draw of the state entries a checkpoint may leave out.
 * @author Mustafa Garip
 */

#include "omitted_entries.hpp"

#include <algorithm>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Reports whether @p state holds a parameter a weight adapter declared. */
            [[nodiscard]] bool holds_adapter(const NN::ModelState& state) noexcept
            {
                const SushiRuntime::span<const NN::StateEntry> entries = state.entries();
                return std::any_of(entries.begin(), entries.end(),
                                   [](const NN::StateEntry& entry)
                                   {
                                       return entry.adapter;
                                   });
            }
        } // namespace

        Status draw_omitted_entries(ExecutionBackend& backend, NN::ModelState& state,
                                    const NN::InitPolicy& initialisers,
                                    SushiRuntime::span<const std::string> fresh)
        {
            if (fresh.empty() && !holds_adapter(state))
                return Status();

            return NN::initialize(backend, state, initialisers);
        }

    } // namespace Apps
} // namespace SushiAI
