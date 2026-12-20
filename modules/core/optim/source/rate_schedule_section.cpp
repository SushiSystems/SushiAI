/**************************************************************************/
/* rate_schedule_section.cpp                                              */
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
 * @file rate_schedule_section.cpp
 * @brief Implements the reader that finds a schedule section's type in the registry.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/rate_schedule_section.hpp>

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/rate_schedule_registry.hpp>
#include "schedule_section.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            using Config::Value;

            /** @brief Returns the type of every registry row, quoted, comma separated. */
            [[nodiscard]] std::string list_types()
            {
                std::array<std::string_view, K_SCHEDULE_REGISTRY.size()> types{};
                for (std::size_t index = 0; index < types.size(); ++index)
                    types[index] = K_SCHEDULE_REGISTRY[index].type;
                return Config::list_quoted(Config::KeySpan(types.data(), types.size()));
            }

            /**
             * @brief Returns the "type" @p section states, or the default when it states none.
             * @return InvalidDescription for a section that is no object or a type that is
             *         no string.
             */
            [[nodiscard]] Result<std::string> stated_type(const Value& section)
            {
                const Config::SectionReader reader(section, Detail::K_SCHEDULE_SECTION);
                SA_TRY(reader.check_object());

                if (!reader.has(Detail::K_SCHEDULE_TYPE_KEY))
                    return std::string(K_DEFAULT_SCHEDULE_TYPE);

                const std::string where = reader.member(Detail::K_SCHEDULE_TYPE_KEY);
                SA_TRY_ASSIGN(const Config::Value& member,
                              section.at(Detail::K_SCHEDULE_TYPE_KEY, where));
                SA_TRY_ASSIGN(const std::string* const stated, Config::read_string(member, where));

                return std::string(*stated);
            }
        } // namespace

        Result<std::unique_ptr<RateSchedule>> read_rate_schedule_section(
            const Config::Value& section) noexcept
        {
            SA_TRY_ASSIGN(const std::string type, stated_type(section));

            const ScheduleEntry* found = nullptr;
            for (const ScheduleEntry& entry : K_SCHEDULE_REGISTRY)
            {
                if (entry.type == type)
                    found = &entry;
            }

            SA_FAIL_IF(found == nullptr, StatusCode::InvalidDescription,
                       "{} is '{}', which is no schedule; this build has: {}",
                       Detail::member_of(Detail::K_SCHEDULE_TYPE_KEY), type, list_types());
            return found->make(section);
        }

        Result<Config::Value> write_rate_schedule_section(const RateSchedule& schedule) noexcept
        {
            return schedule.to_config();
        }

    } // namespace Optim
} // namespace SushiAI
