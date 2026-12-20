/**************************************************************************/
/* rate_schedule_section.hpp                                              */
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
 * @file rate_schedule_section.hpp
 * @brief Declares the reader and the writer of a schedule section of any type.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/rate_schedule.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @brief Reads the schedule section of a training file by the "type" it states.
         * @param section The "schedule" object; one that states no "type" is read as
         *        K_DEFAULT_SCHEDULE_TYPE.
         * @return The schedule, never null; InvalidDescription for a section that is no
         *         object, a "type" that is no string or that K_SCHEDULE_REGISTRY has no row
         *         for, naming every type there is; or what the reader of that type refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<RateSchedule>> read_rate_schedule_section(
            const Config::Value& section) noexcept;

        /**
         * @brief Writes @p schedule as the schedule section of a training file.
         * @return What RateSchedule::to_config returns.
         */
        [[nodiscard]] Result<Config::Value> write_rate_schedule_section(
            const RateSchedule& schedule) noexcept;

    } // namespace Optim
} // namespace SushiAI
