/**************************************************************************/
/* work_sharing_setting.hpp                                               */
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
 * @file work_sharing_setting.hpp
 * @brief Declares apply_work_sharing(), which hands a training file's work sharing to an engine.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/work_sharing.hpp>
#include <SushiAI/config/train_config.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Returns the engine's sharing that a training file's @p sharing names. */
        [[nodiscard]] SushiBLAS::WorkSharing engine_work_sharing(
            Config::WorkSharing sharing) noexcept;

        /**
         * @brief Sets @p engine's work sharing to the one @p spec states.
         * @pre No graph of @p engine's runtime is running.
         * @see applications/programs/README.md, section "Work sharing".
         */
        void apply_work_sharing(const Config::TrainSpec& spec, SushiBLAS::Engine& engine);
    } // namespace Apps
} // namespace SushiAI
