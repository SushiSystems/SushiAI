/**************************************************************************/
/* free_assigner_config.cpp                                               */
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
 * @file free_assigner_config.cpp
 * @brief Implements the assigner settings of one copy of an anchor-free head.
 * @author Mustafa Garip
 */

#include "free_assigner_config.hpp"

#include <vector>

#include <SushiRuntime/core/span.hpp>

namespace SushiAI::Vision::Training
{
    Detect::Free::AssignerConfig free_assigner_config(const FreeModelFacts& facts,
                                                      const Detect::Free::FreeTask& task,
                                                      FreeBranch branch)
    {
        std::vector<float> strides;
        for (const FreeLevelFacts& level : facts.levels)
            strides.push_back(static_cast<float>(level.stride));
        const SushiRuntime::span<const float> level_strides(strides.data(), strides.size());

        const bool one_to_one = branch == FreeBranch::OneToOne;
        const Detect::Free::AssignerConfig& settings =
            one_to_one ? task.one_to_one : task.one_to_many;
        Detect::Free::AssignerConfig config =
            one_to_one ? Detect::Free::one_to_one_assigner_config(facts.classes, level_strides)
                       : Detect::Free::one_to_many_assigner_config(facts.classes, level_strides);
        config.topk = settings.topk;
        config.topk2 = settings.topk2;
        config.alpha = settings.alpha;
        config.beta = settings.beta;
        return config;
    }

} // namespace SushiAI::Vision::Training
