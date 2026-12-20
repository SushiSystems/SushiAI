/**************************************************************************/
/* wsd_schedule_section.cpp                                               */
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
 * @file wsd_schedule_section.cpp
 * @brief Implements the reader and the writer of a wsd schedule section.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/wsd_schedule_section.hpp>

#include <memory>
#include <string>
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
            using Config::Value;

            /** @brief Lists every shape a section may spell, in enumerator order. */
            constexpr DecayShape K_DECAY_SHAPES[] = {DecayShape::Linear, DecayShape::Cosine,
                                                    DecayShape::Sqrt};

            /**
             * @brief Reads the string @p member, named @p where, as the shape it spells.
             * @return Success, or InvalidDescription for a value that is no string or spells
             *         none of "linear", "cosine" and "sqrt".
             */
            Status read_decay_shape(const Value& member, std::string_view where,
                                    WSDSchedule& schedule)
            {
                SA_TRY_ASSIGN(const std::string* const spelled,
                              Config::read_string(member, where));
                for (const DecayShape shape : K_DECAY_SHAPES)
                {
                    if (*spelled == decay_shape_name(shape))
                    {
                        schedule.decay_shape = shape;
                        return Status();
                    }
                }

                SA_FAIL_IF(true, StatusCode::InvalidDescription,
                           "{} is '{}'; it names \"linear\", \"cosine\" or \"sqrt\"", where,
                           *spelled);
                return Status();
            }

            /** @brief Builds the string that spells the shape of @p schedule. */
            Value decay_shape_value(const WSDSchedule& schedule)
            {
                return Value::string(decay_shape_name(schedule.decay_shape));
            }

            /** @brief Lists every key besides "type", in the order the writer states them. */
            const Detail::SectionField<WSDSchedule> K_FIELDS[] = {
                Detail::real_field<&WSDSchedule::base_rate>("base_rate"),
                Detail::whole_field<&WSDSchedule::warmup_iterations>("warmup_iterations"),
                Detail::whole_field<&WSDSchedule::stable_iterations>("stable_iterations"),
                Detail::whole_field<&WSDSchedule::decay_iterations>("decay_iterations"),
                {"decay_shape", &read_decay_shape, &decay_shape_value},
                Detail::real_field<&WSDSchedule::final_rate>("final_rate")};

            /**
             * @brief Checks the numbers JSON cannot hold, then what the schedule's own check
             *        refuses.
             * @return Success, or InvalidDescription naming the key of a number that is not
             *         finite, or the failure of validate_wsd_schedule named as the
             *         section's.
             */
            Status validate_section(const WSDSchedule& schedule)
            {
                SA_TRY(Detail::check_finite("base_rate", schedule.base_rate));
                SA_TRY(Detail::check_finite("final_rate", schedule.final_rate));

                return SA_ANNOTATE(validate_wsd_schedule(schedule), "{}",
                                   Detail::K_SCHEDULE_SECTION);
            }
        } // namespace

        Result<WSDSchedule> read_wsd_schedule_section(const Config::Value& section) noexcept
        {
            WSDSchedule result;
            SA_TRY(Detail::read_fields(section, K_WSD_SCHEDULE_TYPE, K_FIELDS, result));
            SA_TRY(validate_section(result));
            return result;
        }

        Result<Config::Value> write_wsd_schedule_section(const WSDSchedule& schedule) noexcept
        {
            SA_TRY(validate_section(schedule));
            return Detail::write_fields(K_WSD_SCHEDULE_TYPE, K_FIELDS, schedule);
        }

        Result<std::unique_ptr<RateSchedule>> make_rate_schedule(WSDSchedule schedule) noexcept
        {
            SA_TRY(validate_section(schedule));
            return Detail::hold_schedule(std::move(schedule), K_WSD_SCHEDULE_TYPE,
                                         &write_wsd_schedule_section);
        }

        Result<std::unique_ptr<RateSchedule>> make_wsd_schedule(
            const Config::Value& section) noexcept
        {
            SA_TRY_ASSIGN(WSDSchedule read, read_wsd_schedule_section(section));
            return Detail::hold_schedule(std::move(read), K_WSD_SCHEDULE_TYPE,
                                         &write_wsd_schedule_section);
        }

    } // namespace Optim
} // namespace SushiAI
