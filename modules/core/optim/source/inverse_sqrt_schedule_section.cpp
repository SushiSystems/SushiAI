/**************************************************************************/
/* inverse_sqrt_schedule_section.cpp                                      */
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
 * @file inverse_sqrt_schedule_section.cpp
 * @brief Implements the reader and the writer of an inverse_sqrt schedule section.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/inverse_sqrt_schedule_section.hpp>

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
            const Detail::SectionField<InverseSqrtSchedule> K_FIELDS[] = {
                Detail::real_field<&InverseSqrtSchedule::base_rate>("base_rate"),
                Detail::whole_field<&InverseSqrtSchedule::warmup_iterations>("warmup_iterations"),
                Detail::real_field<&InverseSqrtSchedule::final_rate>("final_rate")};

            /**
             * @brief Checks the numbers JSON cannot hold, then what the schedule's own check
             *        refuses.
             * @return Success, or InvalidDescription naming the key of a number that is not
             *         finite, or the failure of validate_inverse_sqrt_schedule named as the
             *         section's.
             */
            Status validate_section(const InverseSqrtSchedule& schedule)
            {
                SA_TRY(Detail::check_finite("base_rate", schedule.base_rate));
                SA_TRY(Detail::check_finite("final_rate", schedule.final_rate));

                return SA_ANNOTATE(validate_inverse_sqrt_schedule(schedule), "{}",
                                   Detail::K_SCHEDULE_SECTION);
            }
        } // namespace

        Result<InverseSqrtSchedule> read_inverse_sqrt_schedule_section(
            const Config::Value& section) noexcept
        {
            InverseSqrtSchedule result;
            SA_TRY(Detail::read_fields(section, K_INVERSE_SQRT_SCHEDULE_TYPE, K_FIELDS, result));
            SA_TRY(validate_section(result));
            return result;
        }

        Result<Config::Value> write_inverse_sqrt_schedule_section(
            const InverseSqrtSchedule& schedule) noexcept
        {
            SA_TRY(validate_section(schedule));
            return Detail::write_fields(K_INVERSE_SQRT_SCHEDULE_TYPE, K_FIELDS, schedule);
        }

        Result<std::unique_ptr<RateSchedule>> make_rate_schedule(
            InverseSqrtSchedule schedule) noexcept
        {
            SA_TRY(validate_section(schedule));
            return Detail::hold_schedule(std::move(schedule), K_INVERSE_SQRT_SCHEDULE_TYPE,
                                         &write_inverse_sqrt_schedule_section);
        }

        Result<std::unique_ptr<RateSchedule>> make_inverse_sqrt_schedule(
            const Config::Value& section) noexcept
        {
            SA_TRY_ASSIGN(InverseSqrtSchedule read, read_inverse_sqrt_schedule_section(section));
            return Detail::hold_schedule(std::move(read), K_INVERSE_SQRT_SCHEDULE_TYPE,
                                         &write_inverse_sqrt_schedule_section);
        }

    } // namespace Optim
} // namespace SushiAI
