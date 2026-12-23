/**************************************************************************/
/* cubic_sparsity.hpp                                                     */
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
 * @file cubic_sparsity.hpp
 * @brief Declares the cubic pruning schedule of Zhu and Gupta.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Returns the share of the channels a model left by stage @p stage - 1 drops at
         *        stage @p stage, so that the whole share follows
         *        s (1 - (1 - stage / stages)^3).
         * @param stage Counted from 1 to @p stages.
         * @return The share, or InvalidDescription for a stage outside 1 to @p stages or an
         *         @p sparsity outside [0, 1).
         */
        [[nodiscard]] Result<double> stage_sparsity(double sparsity, std::int64_t stage,
                                                    std::int64_t stages) noexcept;

    } // namespace Train
} // namespace SushiAI
