/**************************************************************************/
/* cosine_restarts_schedule_section.cpp                                   */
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
 * @file cosine_restarts_schedule_section.cpp
 * @brief Implements the reader and the writer of a cosine_restarts schedule section.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/cosine_restarts_schedule_section.hpp>

#include <memory>
#include <string_view>
#include <utility>
#include <SushiAI/failure/status.hpp>
#include "held_schedule.hpp"
#include "schedule_section.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Lists every key besides "type", in the order the writer states them. */
            const Detail::SectionField<CosineRestartsSchedule> K_FIELDS[] = {
                Detail::real_field<&CosineRestartsSchedule::base_rate>("base_rate"),
                Detail::whole_field<&CosineRestartsSchedule::warmup_iterations>(
                    "warmup_iterations"),
                Detail::whole_field<&CosineRestartsSchedule::first_cycle_iterations>(
                    "first_cycle_iterations"),
                Detail::whole_field<&CosineRestartsSchedule::cycle_multiplier>("cycle_multiplier"),
                Detail::real_field<&CosineRestartsSchedule::final_rate>("final_rate")};

            /**
             * @brief Checks the numbers JSON cannot hold, then what the schedule's own check
             *        refuses.
             * @return Success, or InvalidDescription naming the key of a number that is not
             *         finite, or the failure of validate_cosine_restarts_schedule named as the
             *         section's.
             */
            Status validate_section(const CosineRestartsSchedule& schedule)
            {
                SA_TRY(Detail::check_finite("base_rate", schedule.base_rate));
                SA_TRY(Detail::check_finite("final_rate", schedule.final_rate));

                return SA_ANNOTATE(validate_cosine_restarts_schedule(schedule), "{}",
                                   Detail::K_SCHEDULE_SECTION);
            }
        } // namespace

        Result<CosineRestartsSchedule> read_cosine_restarts_schedule_section(
            const Config::Value& section) noexcept
        {
            CosineRestartsSchedule result;
            SA_TRY(Detail::read_fields(section, K_COSINE_RESTARTS_SCHEDULE_TYPE, K_FIELDS, result));
            SA_TRY(validate_section(result));
            return result;
        }

        Result<Config::Value> write_cosine_restarts_schedule_section(
            const CosineRestartsSchedule& schedule) noexcept
        {
            SA_TRY(validate_section(schedule));
            return Detail::write_fields(K_COSINE_RESTARTS_SCHEDULE_TYPE, K_FIELDS, schedule);
        }

        Result<std::unique_ptr<RateSchedule>> make_rate_schedule(
            CosineRestartsSchedule schedule) noexcept
        {
            SA_TRY(validate_section(schedule));
            return Detail::hold_schedule(std::move(schedule), K_COSINE_RESTARTS_SCHEDULE_TYPE,
                                         &write_cosine_restarts_schedule_section);
        }

        Result<std::unique_ptr<RateSchedule>> make_cosine_restarts_schedule(
            const Config::Value& section) noexcept
        {
            SA_TRY_ASSIGN(CosineRestartsSchedule read,
                          read_cosine_restarts_schedule_section(section));
            return Detail::hold_schedule(std::move(read), K_COSINE_RESTARTS_SCHEDULE_TYPE,
                                         &write_cosine_restarts_schedule_section);
        }

    } // namespace Optim
} // namespace SushiAI
