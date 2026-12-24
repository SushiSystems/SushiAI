/**************************************************************************/
/* step_losses.hpp                                                        */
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
 * @file step_losses.hpp
 * @brief Declares StepLosses, the loss and the published terms of one run of a detection step.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace SushiAI::Vision::Training
{
    /** @brief Holds one published metric value of a training graph. */
    struct StepTerm
    {
        std::string name;   /**< The name the objective publishes the value under. */
        double value = 0.0; /**< Its value at the run. */
    };

    /** @brief Holds what a run of a detection step computed. */
    struct StepLosses
    {
        double total = 0.0;          /**< The loss the step differentiates. */
        std::vector<StepTerm> terms; /**< Every published metric value, in graph order. */

        /** @brief Returns the value of the term called @p name, or 0 when none is. */
        [[nodiscard]] double value_of(std::string_view name) const noexcept
        {
            for (const StepTerm& term : terms)
            {
                if (term.name == name)
                    return term.value;
            }
            return 0.0;
        }
    };

} // namespace SushiAI::Vision::Training
