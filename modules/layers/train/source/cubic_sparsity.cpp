/**************************************************************************/
/* cubic_sparsity.cpp                                                     */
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
 * @file cubic_sparsity.cpp
 * @brief Implements the cubic pruning schedule.
 * @author Mustafa Garip
 */

#include <SushiAI/train/cubic_sparsity.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Returns the share dropped after @p stage of @p stages stages. */
            [[nodiscard]] double dropped_after(double sparsity, std::int64_t stage,
                                               std::int64_t stages) noexcept
            {
                const double rest =
                    1.0 - static_cast<double>(stage) / static_cast<double>(stages);
                return sparsity * (1.0 - rest * rest * rest);
            }
        } // namespace

        Result<double> stage_sparsity(double sparsity, std::int64_t stage,
                                      std::int64_t stages) noexcept
        {
            SA_FAIL_IF(!(sparsity >= 0.0 && sparsity < 1.0), StatusCode::InvalidDescription,
                       "a sparsity of {} is not in [0, 1)", sparsity);
            SA_FAIL_IF(stage < 1 || stage > stages, StatusCode::InvalidDescription,
                       "stage {} is not one of 1 to {}", stage, stages);

            const double before = dropped_after(sparsity, stage - 1, stages);
            const double after = dropped_after(sparsity, stage, stages);
            return 1.0 - (1.0 - after) / (1.0 - before);
        }

    } // namespace Train
} // namespace SushiAI
