/**************************************************************************/
/* scheduled_sum_factory.hpp                                              */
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
 * @file scheduled_sum_factory.hpp
 * @brief Declares the factory of a sum whose term weights ramp over epochs.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Holds the "type" a training file states for a sum with ramped weights. */
        inline constexpr std::string_view K_SCHEDULED_SUM_TYPE = "scheduled_sum";

        /**
         * @brief Builds a sum with ramped weights from "terms", "ramp_epochs" and "ramp_start" (0).
         *
         * A term's "weight" (1) ramps to its "final_weight" (its weight) over those epochs.
         * @return The objective, or InvalidDescription for a bad key or term or an all-zero end.
         */
        [[nodiscard]] Result<std::unique_ptr<Objective>> make_scheduled_sum(
            const ObjectiveContext& given, const Config::Value& attributes,
            std::string_view context) noexcept;

    } // namespace Train
} // namespace SushiAI
