/**************************************************************************/
/* cosine_restarts_schedule_section.hpp                                   */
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
 * @file cosine_restarts_schedule_section.hpp
 * @brief Declares the reader and the writer of a cosine_restarts schedule section.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/cosine_restarts_schedule.hpp>
#include <SushiAI/optim/rate_schedule.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @brief Holds the "type" a schedule section states when it describes a
         *        CosineRestartsSchedule.
         */
        inline constexpr std::string_view K_COSINE_RESTARTS_SCHEDULE_TYPE = "cosine_restarts";

        /**
         * @brief Reads the schedule section of a training file as a CosineRestartsSchedule.
         * @param section The "schedule" object, with its "type" or with the type taken out.
         * @return The schedule, a key left out keeping the default of its field, or
         *         InvalidDescription naming the key: a key the section does not have, a
         *         value of another kind, another "type", a rate that is not finite, or
         *         what validate_cosine_restarts_schedule refuses.
         */
        [[nodiscard]] Result<CosineRestartsSchedule> read_cosine_restarts_schedule_section(
            const Config::Value& section) noexcept;

        /**
         * @brief Writes a CosineRestartsSchedule as the schedule section of a training file.
         * @return The "schedule" object with its "type" and every key, or InvalidDescription
         *         for a rate that is not finite and for what
         *         validate_cosine_restarts_schedule refuses.
         */
        [[nodiscard]] Result<Config::Value> write_cosine_restarts_schedule_section(
            const CosineRestartsSchedule& schedule) noexcept;

        /**
         * @brief Returns @p schedule as the schedule of a run.
         * @return The schedule, or InvalidDescription for what
         *         write_cosine_restarts_schedule_section refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<RateSchedule>> make_rate_schedule(
            CosineRestartsSchedule schedule) noexcept;

        /**
         * @brief Reads a cosine_restarts schedule section as the schedule of a run.
         * @return The schedule, or what read_cosine_restarts_schedule_section refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<RateSchedule>> make_cosine_restarts_schedule(
            const Config::Value& section) noexcept;

    } // namespace Optim
} // namespace SushiAI
