/**************************************************************************/
/* yolox_one_level_case.hpp                                               */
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
 * @file yolox_one_level_case.hpp
 * @brief Provides the facts and objective of one image on a 1 by 4 YOLOX grid of stride 8.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <utility>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/vision/training/yolox_objective.hpp>

namespace SushiAI::YoloxOneLevelTest
{
    /** @brief Holds the classes of the class port. */
    inline constexpr std::int64_t K_CLASSES = 1;

    /** @brief Holds the columns of the only grid row. */
    inline constexpr std::int64_t K_CELLS = 4;

    /** @brief Returns the facts of one image on a 1 by 4 grid of stride 8. */
    inline Vision::Training::YoloxModelFacts make_facts()
    {
        Vision::Training::YoloxModelFacts facts;
        facts.levels = {{1, K_CELLS, 8}};
        facts.ports = {{"level0.classes", "level0.boxes", "level0.objectness"}};
        facts.classes = K_CLASSES;
        return facts;
    }

    /** @brief Returns the objective over make_facts() with @p settings. */
    [[nodiscard]] inline Result<Vision::Training::YoloxObjective> make_objective(
        Vision::Training::YoloxLossSettings settings = {})
    {
        return Vision::Training::YoloxObjective::make(
            make_facts(), Vision::Detect::Yolox::YoloxTask{}, 1, settings);
    }

} // namespace SushiAI::YoloxOneLevelTest
