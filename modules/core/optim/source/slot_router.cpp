/**************************************************************************/
/* slot_router.cpp                                                        */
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
 * @file slot_router.cpp
 * @brief Implements the rules that give parameter slots to the parts of a composite optimizer.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/slot_router.hpp>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/optim/name_pattern.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /**
             * @brief Reads the patterns the exclude key of @p entry lists.
             * @param where What to call the entry in a diagnostic.
             * @return The patterns, none for an absent key, or InvalidDescription for a value
             *         that is no array of strings.
             */
            [[nodiscard]] Result<std::vector<std::string>> read_excluded(
                const Config::Value& entry, std::string_view where)
            {
                std::vector<std::string> excluded;

                if (!entry.has(K_SLOT_EXCLUDE_KEY))
                    return excluded;

                const std::string list = Config::member_of(where, K_SLOT_EXCLUDE_KEY);
                SA_TRY_ASSIGN(const Config::Value& stated, entry.at(K_SLOT_EXCLUDE_KEY, where));
                SA_TRY_ASSIGN(const std::vector<Config::Value>& patterns, stated.as_array(list));

                for (std::size_t index = 0; index < patterns.size(); ++index)
                {
                    SA_TRY_ASSIGN(const std::string& pattern,
                                  patterns[index].as_string(Config::entry_of(list, index)));
                    excluded.push_back(pattern);
                }

                return excluded;
            }
        } // namespace

        std::int32_t slot_layer_rank(const ParameterSlot& slot) noexcept
        {
            return slot.original_shape.rank() != 0 ? slot.original_shape.rank()
                                                   : static_cast<std::int32_t>(slot.parameter.rank);
        }

        bool takes_slot(const SlotRule& rule, const ParameterSlot& slot) noexcept
        {
            if (slot_layer_rank(slot) < rule.min_rank)
                return false;

            if (!matches_name_pattern(rule.match, slot.name))
                return false;

            return !matches_any_pattern(
                SushiRuntime::span<const std::string>(rule.exclude.data(), rule.exclude.size()),
                slot.name);
        }

        Status check_slot_rule(const SlotRule& rule, std::string_view where) noexcept
        {
            SA_TRY(check_name_pattern(rule.match, Config::member_of(where, K_SLOT_MATCH_KEY)));

            for (const std::string& pattern : rule.exclude)
            {
                SA_TRY(check_name_pattern(pattern,
                                          Config::member_of(where, K_SLOT_EXCLUDE_KEY)));
            }

            SA_FAIL_IF(rule.min_rank < 0, StatusCode::InvalidDescription,
                       "{} must be at least 0, but it is {}",
                       Config::member_of(where, K_SLOT_MIN_RANK_KEY), rule.min_rank);

            return Status();
        }

        Result<SlotRule> read_slot_rule(const Config::Value& entry,
                                        std::string_view where) noexcept
        {
            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]() -> Result<SlotRule>
            {
                SlotRule rule;

                if (entry.has(K_SLOT_MATCH_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value& stated, entry.at(K_SLOT_MATCH_KEY, where));
                    SA_TRY_ASSIGN(const std::string& pattern,
                                  stated.as_string(Config::member_of(where, K_SLOT_MATCH_KEY)));
                    rule.match = pattern;
                }

                SA_TRY_ASSIGN(rule.exclude, read_excluded(entry, where));

                if (entry.has(K_SLOT_MIN_RANK_KEY))
                {
                    const std::string key = Config::member_of(where, K_SLOT_MIN_RANK_KEY);
                    SA_TRY_ASSIGN(const Config::Value& stated,
                                  entry.at(K_SLOT_MIN_RANK_KEY, where));
                    SA_TRY_ASSIGN(const std::int64_t rank, stated.as_int(key));
                    SA_FAIL_IF(rank < 0 || rank > K_MAX_RANK, StatusCode::InvalidDescription,
                               "{} must lie in [0, {}], but it is {}", key, K_MAX_RANK, rank);
                    rule.min_rank = static_cast<std::int32_t>(rank);
                }

                SA_TRY(check_slot_rule(rule, where));

                return rule;
            });
        }

        Result<std::vector<std::size_t>> route_slots(
            SushiRuntime::span<const ParameterSlot> slots,
            SushiRuntime::span<const SlotRule> rules) noexcept
        {
            SA_FAIL_IF(rules.empty(), StatusCode::InvalidDescription,
                       "Parameter slots are routed by at least one rule, and none was given");

            return Detail::guard_value(Detail::SeamPhase::Allocate,
                                       [&]() -> Result<std::vector<std::size_t>>
            {
                std::vector<std::size_t> rule_of_slot;
                std::vector<std::size_t> taken(rules.size(), 0);
                rule_of_slot.reserve(slots.size());

                for (const ParameterSlot& slot : slots)
                {
                    std::size_t rule = 0;

                    while (rule < rules.size() && !takes_slot(rules[rule], slot))
                        ++rule;

                    SA_FAIL_IF(rule == rules.size(), StatusCode::InvalidDescription,
                               "no rule takes parameter '{}'; a rule that states no condition "
                               "takes every parameter the rules before it left",
                               slot.name);
                    rule_of_slot.push_back(rule);
                    ++taken[rule];
                }

                for (std::size_t rule = 0; rule < rules.size(); ++rule)
                {
                    SA_FAIL_IF(taken[rule] == 0, StatusCode::InvalidDescription,
                               "rule {} takes no parameter: its conditions hold for none, or "
                               "an earlier rule takes every parameter they hold for",
                               rule);
                }

                return rule_of_slot;
            });
        }
    } // namespace Optim
} // namespace SushiAI
