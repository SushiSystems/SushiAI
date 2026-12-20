/**************************************************************************/
/* run_footprint.hpp                                                      */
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
 * @file run_footprint.hpp
 * @brief Declares the bytes a prepared run holds, by what holds them.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/memory_plan.hpp>

namespace SushiAI
{
    namespace Apps
    {
        class RunBuild;

        /** @brief Holds the bytes of a run's tensors, by what holds them. */
        struct RunFootprint
        {
            std::uint64_t parameters = 0;      /**< The learnable tensors of the model. */
            std::uint64_t buffers = 0;         /**< The running tensors of the model. */
            std::uint64_t gradients = 0;       /**< One gradient a learnable tensor. */
            std::uint64_t optimizer_state = 0; /**< The tensors the optimizer keeps. */
            std::uint64_t kept_state = 0;      /**< The tensors of the other run state keepers. */
            std::vector<Graph::Arena> arenas;  /**< The arenas the step's memory plan asks for. */
        };

        /** @brief Returns the bytes of every arena of @p footprint. */
        [[nodiscard]] std::uint64_t arena_bytes(const RunFootprint& footprint) noexcept;

        /** @brief Returns the bytes of everything @p footprint counts. */
        [[nodiscard]] std::uint64_t total_bytes(const RunFootprint& footprint) noexcept;

        /**
         * @brief Measures what @p build allocated for its run.
         * @return The footprint, or the failure of a keeper that cannot list its state.
         */
        [[nodiscard]] Result<RunFootprint> measure_footprint(RunBuild& build);
    } // namespace Apps
} // namespace SushiAI
