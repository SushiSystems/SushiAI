/**************************************************************************/
/* work_sharing_setting.cpp                                               */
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
 * @file work_sharing_setting.cpp
 * @brief Implements apply_work_sharing() and the mapping of a file's sharing to the engine's.
 * @author Mustafa Garip
 */

#include "work_sharing_setting.hpp"

namespace SushiAI
{
    namespace Apps
    {
        SushiBLAS::WorkSharing engine_work_sharing(Config::WorkSharing sharing) noexcept
        {
            switch (sharing)
            {
                case Config::WorkSharing::Off: return SushiBLAS::WorkSharing::Off;
                case Config::WorkSharing::Time: return SushiBLAS::WorkSharing::Time;
                case Config::WorkSharing::Energy: return SushiBLAS::WorkSharing::Energy;
            }
            return SushiBLAS::WorkSharing::Off;
        }

        void apply_work_sharing(const Config::TrainSpec& spec, SushiBLAS::Engine& engine)
        {
            engine.set_work_sharing(engine_work_sharing(spec.work_sharing));
        }
    } // namespace Apps
} // namespace SushiAI
