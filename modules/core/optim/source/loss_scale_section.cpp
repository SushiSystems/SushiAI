/**************************************************************************/
/* loss_scale_section.cpp                                                 */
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
 * @file loss_scale_section.cpp
 * @brief Implements the reader of the "loss_scaling" member of a training file's precision.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/loss_scale_section.hpp>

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
                std::string_view key;              /**< Names the member. */
                double LossScaleOptions::* option; /**< Points at the option it fills. */
            };

            /** @brief Lists the real members, in the order the options declare them. */
            constexpr RealField K_REAL_FIELDS[] = {
                {"initial", &LossScaleOptions::initial},
                {"growth", &LossScaleOptions::growth},
                {"backoff", &LossScaleOptions::backoff},
                {"minimum", &LossScaleOptions::minimum},
                {"maximum", &LossScaleOptions::maximum},
            };

            /** @brief Names the member that states the clean steps between two growths. */
            constexpr std::string_view K_GROWTH_INTERVAL_KEY = "growth_interval";

            /** @brief Lists the keys the object may carry. */
            constexpr std::string_view K_KEYS[] = {
                "initial", "growth", "backoff", "growth_interval", "minimum", "maximum",
            };

            /** @brief Reads the members of an object into options; an allocation throw escapes. */
            [[nodiscard]] Result<LossScaleOptions> read_options(const Config::Value& section)
            {
                const Config::SectionReader reader(section, K_LOSS_SCALING_SECTION);
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

                LossScaleOptions options;
                for (const RealField& field : K_REAL_FIELDS)
                {
                    if (!reader.has(field.key))
                        continue;

                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(field.key));
                    SA_TRY_ASSIGN(options.*field.option,
                                  Config::read_real(*member, reader.member(field.key)));
                }

                if (reader.has(K_GROWTH_INTERVAL_KEY))
                {
                    const std::string where = reader.member(K_GROWTH_INTERVAL_KEY);
                    SA_TRY_ASSIGN(const Config::Value* const member,
                                  reader.find(K_GROWTH_INTERVAL_KEY));
                    SA_TRY_ASSIGN(const std::int64_t interval,
                                  Config::read_whole(*member, where));
                    SA_FAIL_IF(interval <= 0, StatusCode::InvalidDescription,
                               "{} must be positive, but it is {}", where, interval);
                    options.growth_interval = static_cast<std::uint64_t>(interval);
                }

                SA_TRY(SA_ANNOTATE(LossScaleState::make(options).status(), "{}",
                                   K_LOSS_SCALING_SECTION));
                return options;
            }

            /** @brief Reads a section that is not null; an allocation throw escapes. */
            [[nodiscard]] Result<std::optional<LossScaleOptions>> read_stated(
                const Config::Value& section)
            {
                if (section.kind() == Config::Kind::Bool)
                {
                    SA_TRY_ASSIGN(const bool scales, section.as_bool(K_LOSS_SCALING_SECTION));
                    return scales ? std::optional<LossScaleOptions>(LossScaleOptions())
                                  : std::optional<LossScaleOptions>();
                }

                SA_FAIL_IF(section.kind() != Config::Kind::Object,
                           StatusCode::InvalidDescription,
                           "{} must be a boolean or an object, but it is {}",
                           K_LOSS_SCALING_SECTION, Config::kind_name(section.kind()));

                SA_TRY_ASSIGN(const LossScaleOptions options, read_options(section));
                return std::optional<LossScaleOptions>(options);
            }
        } // namespace

        Result<std::optional<LossScaleOptions>> read_loss_scaling(const Config::Value& section,
                                                                  bool narrows) noexcept
        {
            if (section.is_null())
                return narrows ? std::optional<LossScaleOptions>(LossScaleOptions())
                               : std::optional<LossScaleOptions>();

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                  [&section]() { return read_stated(section); });
        }

    } // namespace Optim
} // namespace SushiAI
