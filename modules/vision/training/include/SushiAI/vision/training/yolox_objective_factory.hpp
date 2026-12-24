/**************************************************************************/
/* yolox_objective_factory.hpp                                            */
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
 * @file yolox_objective_factory.hpp
 * @brief Declares the building of a YoloxObjective from an objective section.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <memory>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/vision/training/yolox_objective.hpp>

namespace SushiAI::Vision::Training
{
    /**
     * @brief Builds the objective of an objective section of type "yolox".
     * @param attributes "type", and optionally "box_gain", "l1_epochs" and "sample_weight".
     * @return The objective, InvalidDescription for a missing task or a key or port that does
     *         not fit, or Incompatible for data of another class count.
     */
    [[nodiscard]] Result<YoloxObjective> build_yolox_objective(
        const Train::ObjectiveContext& given, const Config::Value& attributes) noexcept;

    /**
     * @brief Builds build_yolox_objective() behind the interface, for the objective registry.
     * @param context What to call the objective in a diagnostic.
     */
    [[nodiscard]] Result<std::unique_ptr<Train::Objective>> make_yolox_objective(
        const Train::ObjectiveContext& given, const Config::Value& attributes,
        std::string_view context) noexcept;

} // namespace SushiAI::Vision::Training
