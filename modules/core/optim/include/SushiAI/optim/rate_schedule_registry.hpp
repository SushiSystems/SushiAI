/**************************************************************************/
/* rate_schedule_registry.hpp                                             */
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
 * @file rate_schedule_registry.hpp
 * @brief Declares the table of every schedule a training file may name.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <memory>
#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/cosine_restarts_schedule_section.hpp>
#include <SushiAI/optim/cosine_schedule_section.hpp>
#include <SushiAI/optim/inverse_sqrt_schedule_section.hpp>
#include <SushiAI/optim/linear_schedule_section.hpp>
#include <SushiAI/optim/one_cycle_schedule_section.hpp>
#include <SushiAI/optim/rate_schedule.hpp>
#include <SushiAI/optim/step_schedule_section.hpp>
#include <SushiAI/optim/wsd_schedule_section.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @brief Reads a schedule section of one type as the schedule of a run.
         * @param section The "schedule" object, with its "type" or with the type taken out.
         * @return The schedule, or the failure that refused the section.
         */
        using ScheduleFactory =
            Result<std::unique_ptr<RateSchedule>> (*)(const Config::Value& section);

        /**
         * @struct ScheduleEntry
         * @brief One row of @ref K_SCHEDULE_REGISTRY.
         */
        struct ScheduleEntry
        {
            /** @brief The "type" a schedule section states. */
            std::string_view type;

            /** @brief What reads a section of that type. */
            ScheduleFactory make;
        };

        /** @brief Every schedule a training file may name. */
        inline constexpr std::array<ScheduleEntry, 7> K_SCHEDULE_REGISTRY = {
            ScheduleEntry{K_STEP_SCHEDULE_TYPE, &make_step_schedule},
            ScheduleEntry{K_COSINE_SCHEDULE_TYPE, &make_cosine_schedule},
            ScheduleEntry{K_WSD_SCHEDULE_TYPE, &make_wsd_schedule},
            ScheduleEntry{K_ONE_CYCLE_SCHEDULE_TYPE, &make_one_cycle_schedule},
            ScheduleEntry{K_COSINE_RESTARTS_SCHEDULE_TYPE, &make_cosine_restarts_schedule},
            ScheduleEntry{K_LINEAR_SCHEDULE_TYPE, &make_linear_schedule},
            ScheduleEntry{K_INVERSE_SQRT_SCHEDULE_TYPE, &make_inverse_sqrt_schedule},
        };

        /** @brief Holds the type a section that states none is read as. */
        inline constexpr std::string_view K_DEFAULT_SCHEDULE_TYPE = K_STEP_SCHEDULE_TYPE;

    } // namespace Optim
} // namespace SushiAI
