/**************************************************************************/
/* weight_ema_section.cpp                                                 */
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
 * @file weight_ema_section.cpp
 * @brief Implements the reader of the "ema" value of a training file.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/weight_ema_section.hpp>

#include <cstdint>
#include <iterator>
#include <string>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names a real member of the object and the option it fills. */
            struct RealField
            {
                std::string_view key;        /**< Names the member. */
                double EMAOptions::* option; /**< Points at the option it fills. */
            };

            /** @brief Names a count member of the object and the option it fills. */
            struct CountField
            {
                std::string_view key;               /**< Names the member. */
                std::uint64_t EMAOptions::* option; /**< Points at the option it fills. */
            };

            /** @brief Lists the real members, in the order the options declare them. */
            constexpr RealField K_REAL_FIELDS[] = {
                {"decay", &EMAOptions::decay},
                {"warmup_tau", &EMAOptions::warmup_tau},
            };

            /** @brief Lists the count members, in the order the options declare them. */
            constexpr CountField K_COUNT_FIELDS[] = {
                {"update_every", &EMAOptions::update_every},
                {"swa_start_step", &EMAOptions::swa_start_step},
            };

            /** @brief Names the member that asks for a uniform mean. */
            constexpr std::string_view K_SWA_MODE_KEY = "swa_mode";

            /** @brief Lists the keys the object may carry. */
            constexpr std::string_view K_KEYS[] = {
                "decay", "warmup_tau", "update_every", "swa_mode", "swa_start_step",
            };

            /** @brief Reads the members of an object; an allocation throw escapes. */
            [[nodiscard]] Result<std::optional<EMAOptions>> read_stated(
                const Config::Value& section)
            {
                const Config::SectionReader reader(section, K_EMA_SECTION);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

                EMAOptions options;
                for (const RealField& field : K_REAL_FIELDS)
                {
                    if (!reader.has(field.key))
                        continue;

                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(field.key));
                    SA_TRY_ASSIGN(options.*field.option,
                                  Config::read_real(*member, reader.member(field.key)));
                }

                for (const CountField& field : K_COUNT_FIELDS)
                {
                    if (!reader.has(field.key))
                        continue;

                    const std::string where = reader.member(field.key);
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(field.key));
                    SA_TRY_ASSIGN(const std::int64_t count, Config::read_whole(*member, where));
                    SA_FAIL_IF(count < 0, StatusCode::InvalidDescription,
                               "{} must be at least 0, but it is {}", where, count);
                    options.*field.option = static_cast<std::uint64_t>(count);
                }

                if (reader.has(K_SWA_MODE_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_SWA_MODE_KEY));
                    SA_TRY_ASSIGN(options.swa_mode,
                                  member->as_bool(reader.member(K_SWA_MODE_KEY)));
                }

                SA_TRY(SA_ANNOTATE(check_ema_options(options), "{}", K_EMA_SECTION));
                return std::optional<EMAOptions>(options);
            }
        } // namespace

        Result<std::optional<EMAOptions>> read_ema_section(const Config::Value& section) noexcept
        {
            if (section.is_null())
                return std::optional<EMAOptions>();

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                  [&section]() { return read_stated(section); });
        }
    } // namespace Optim
} // namespace SushiAI
