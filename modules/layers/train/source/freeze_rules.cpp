/**************************************************************************/
/* freeze_rules.cpp                                                       */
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
 * @file freeze_rules.cpp
 * @brief Implements the reader of the "freeze" list and the question of what it freezes.
 * @author Mustafa Garip
 */

#include <SushiAI/train/freeze_rules.hpp>

#include <cstddef>
#include <limits>
#include <utility>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/optim/name_pattern.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            constexpr std::string_view K_MATCH_KEY = "match";
            constexpr std::string_view K_UNTIL_EPOCH_KEY = "until_epoch";
            constexpr std::string_view K_WARMUP_KEY = "unfreeze_warmup_steps";

            /** @brief Lists the keys a freeze-rule object may carry. */
            constexpr std::string_view K_RULE_KEYS[] = {
                K_MATCH_KEY,
                K_UNTIL_EPOCH_KEY,
                K_WARMUP_KEY,
            };

            /** @brief Reads the "match" string of a rule and checks that it can match a name. */
            [[nodiscard]] Result<std::string> read_match(const Config::Value& member,
                                                         const std::string& where)
            {
                SA_TRY_ASSIGN(const std::string* const pattern,
                              Config::read_string(member, where));
                SA_TRY(Optim::check_name_pattern(*pattern, where));
                return *pattern;
            }

            /** @brief Reads the two numbers a rule object may state beside its pattern. */
            [[nodiscard]] Status read_thaw(const Config::SectionReader& reader, FreezeRule& rule)
            {
                if (reader.has(K_UNTIL_EPOCH_KEY))
                {
                    const std::string where = reader.member(K_UNTIL_EPOCH_KEY);
                    SA_TRY_ASSIGN(const Config::Value* const member,
                                  reader.find(K_UNTIL_EPOCH_KEY));
                    SA_TRY_ASSIGN(const std::int64_t epoch, Config::read_whole(*member, where));
                    SA_FAIL_IF(epoch <= 0 || epoch > std::numeric_limits<std::int32_t>::max(),
                               StatusCode::InvalidDescription,
                               "{} must be a positive 32-bit epoch, but it is {}", where, epoch);
                    rule.until_epoch = static_cast<std::int32_t>(epoch);
                }

                if (reader.has(K_WARMUP_KEY))
                {
                    const std::string where = reader.member(K_WARMUP_KEY);
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_WARMUP_KEY));
                    SA_TRY_ASSIGN(const std::int64_t steps, Config::read_whole(*member, where));
                    SA_FAIL_IF(steps < 0, StatusCode::InvalidDescription,
                               "{} must not be negative, but it is {}", where, steps);
                    SA_FAIL_IF(!rule.until_epoch, StatusCode::InvalidDescription,
                               "{} needs 'until_epoch': a rule that never thaws has no warmup",
                               where);
                    rule.unfreeze_warmup_steps = steps;
                }

                return Status();
            }

            /** @brief Reads one entry of the list, a pattern string or a rule object. */
            [[nodiscard]] Result<FreezeRule> read_rule(const Config::Value& entry,
                                                       const std::string& where)
            {
                FreezeRule rule;
                if (entry.kind() == Config::Kind::String)
                {
                    SA_TRY_ASSIGN(rule.match, read_match(entry, where));
                    return rule;
                }

                const Config::SectionReader reader(entry, where);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_RULE_KEYS, std::size(K_RULE_KEYS))));
                SA_TRY_ASSIGN(const Config::Value* const match, reader.find(K_MATCH_KEY));
                SA_TRY_ASSIGN(rule.match, read_match(*match, reader.member(K_MATCH_KEY)));
                SA_TRY(read_thaw(reader, rule));
                return rule;
            }
        } // namespace

        Result<std::vector<FreezeRule>> read_freeze_rules(const Config::Value& section,
                                                          std::string_view context) noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                [&section, context]()
                                                    -> Result<std::vector<FreezeRule>>
            {
                std::vector<FreezeRule> rules;
                if (section.is_null())
                    return rules;

                const std::string where(context);
                SA_TRY_ASSIGN(const std::vector<Config::Value>* const entries,
                              Config::read_array(section, where));

                rules.reserve(entries->size());
                for (std::size_t index = 0; index < entries->size(); ++index)
                {
                    SA_TRY_ASSIGN(FreezeRule rule,
                                  read_rule((*entries)[index], Config::entry_of(where, index)));
                    rules.push_back(std::move(rule));
                }

                return rules;
            });
        }

        bool is_frozen_at(SushiRuntime::span<const FreezeRule> rules, std::string_view name,
                          std::int64_t epoch) noexcept
        {
            for (const FreezeRule& rule : rules)
            {
                const bool holds = !rule.until_epoch || epoch < *rule.until_epoch;
                if (holds && Optim::matches_name_pattern(rule.match, name))
                    return true;
            }

            return false;
        }

        Status check_freeze_rules_used(SushiRuntime::span<const FreezeRule> rules,
                                       SushiRuntime::span<const std::string> names) noexcept
        {
            for (const FreezeRule& rule : rules)
            {
                bool used = false;
                for (const std::string& name : names)
                    used = used || Optim::matches_name_pattern(rule.match, name);

                SA_FAIL_IF(!used, StatusCode::InvalidDescription,
                           "The freeze rule '{}' matches the name of no parameter of the model",
                           rule.match);
            }

            return Status();
        }

    } // namespace Train
} // namespace SushiAI
