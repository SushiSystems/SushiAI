/**************************************************************************/
/* warmup_section.cpp                                                     */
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
 * @file warmup_section.cpp
 * @brief Implements the reader of the "warmup" value and the ramp it puts on each group.
 * @author Mustafa Garip
 */

#include <SushiAI/train/warmup_section.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Names the member that states the epochs of the ramp. */
            constexpr std::string_view K_EPOCHS_KEY = "epochs";

            /** @brief Names the member that states the least updates of the ramp. */
            constexpr std::string_view K_MIN_UPDATES_KEY = "min_updates";

            /** @brief Names the member that states the momentum the ramp starts from. */
            constexpr std::string_view K_MOMENTUM_KEY = "momentum";

            /** @brief Lists the keys the object may carry. */
            constexpr std::string_view K_KEYS[] = {K_EPOCHS_KEY, K_MIN_UPDATES_KEY,
                                                   K_MOMENTUM_KEY};

            /** @brief Reads an object; an allocation throw escapes. */
            [[nodiscard]] Result<WarmupOptions> read_options(const Config::Value& section)
            {
                const Config::SectionReader reader(section, K_WARMUP_SECTION);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

                WarmupOptions options;
                if (reader.has(K_EPOCHS_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_EPOCHS_KEY));
                    SA_TRY_ASSIGN(options.epochs,
                                  Config::read_real(*member, reader.member(K_EPOCHS_KEY)));
                }

                if (reader.has(K_MIN_UPDATES_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member,
                                  reader.find(K_MIN_UPDATES_KEY));
                    SA_TRY_ASSIGN(options.min_updates,
                                  Config::read_whole(*member, reader.member(K_MIN_UPDATES_KEY)));
                }

                if (reader.has(K_MOMENTUM_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_MOMENTUM_KEY));
                    SA_TRY_ASSIGN(const double momentum,
                                  Config::read_real(*member, reader.member(K_MOMENTUM_KEY)));
                    SA_FAIL_IF(!(momentum >= 0.0 && momentum < 1.0),
                               StatusCode::InvalidDescription, "{} must lie in [0, 1), but is {}",
                               reader.member(K_MOMENTUM_KEY), momentum);
                    options.momentum = momentum;
                }

                SA_FAIL_IF(!(options.epochs >= 0.0) || !std::isfinite(options.epochs)
                               || options.min_updates < 0,
                           StatusCode::InvalidDescription,
                           "{} states a negative or non-finite length: {} epochs, {} updates",
                           K_WARMUP_SECTION, options.epochs, options.min_updates);
                SA_FAIL_IF(options.epochs == 0.0 && options.min_updates == 0,
                           StatusCode::InvalidDescription,
                           "{} ramps over nothing; state '{}' or '{}' above 0",
                           K_WARMUP_SECTION, K_EPOCHS_KEY, K_MIN_UPDATES_KEY);
                return options;
            }
        } // namespace

        Result<std::optional<WarmupOptions>> read_warmup_section(
            const Config::Value& section) noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                [&]() -> Result<std::optional<WarmupOptions>>
            {
                if (section.is_null())
                    return std::optional<WarmupOptions>();

                SA_TRY_ASSIGN(const WarmupOptions options, read_options(section));
                return std::optional<WarmupOptions>(options);
            });
        }

        std::uint64_t warmup_updates(const WarmupOptions& options,
                                     std::uint64_t updates_per_epoch) noexcept
        {
            const auto ramped = static_cast<std::uint64_t>(
                std::llround(options.epochs * static_cast<double>(updates_per_epoch)));
            return std::max(ramped, static_cast<std::uint64_t>(options.min_updates));
        }

        Status apply_warmup(const std::optional<WarmupOptions>& warmup,
                            std::uint64_t updates_per_epoch,
                            std::vector<Optim::ParameterGroup>& groups) noexcept
        {
            for (std::size_t index = 0; index < groups.size(); ++index)
            {
                Optim::ParameterGroup& group = groups[index];
                if (!warmup)
                {
                    SA_FAIL_IF(group.warmup_initial_lr != 0.0, StatusCode::InvalidDescription,
                               "parameter group {} states a warmup_initial_lr of {}, but the "
                               "training file states no 'warmup'; add one or remove the key",
                               index, group.warmup_initial_lr);
                    continue;
                }

                group.warmup_from_step = 0;
                group.warmup_steps = warmup_updates(*warmup, updates_per_epoch);
                group.warmup_momentum = warmup->momentum;
            }

            return Status();
        }

    } // namespace Train
} // namespace SushiAI
