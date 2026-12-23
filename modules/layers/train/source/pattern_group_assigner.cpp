/**************************************************************************/
/* pattern_group_assigner.cpp                                             */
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
 * @file pattern_group_assigner.cpp
 * @brief Implements the assigner that sorts parameters by ordered patterns of their names.
 * @author Mustafa Garip
 */

#include <SushiAI/train/pattern_group_assigner.hpp>

#include <cstddef>
#include <iterator>
#include <utility>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/optim/name_pattern.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Names the member that states the pattern of a rule. */
            constexpr std::string_view K_MATCH_KEY = "match";

            /** @brief Names the member that states the lr_scale of a rule's group. */
            constexpr std::string_view K_LR_SCALE_KEY = "lr_scale";

            /** @brief Names the member that states the weight decay of a rule's group. */
            constexpr std::string_view K_WEIGHT_DECAY_KEY = "weight_decay";

            /** @brief Names the member that states whether a rule's group decays. */
            constexpr std::string_view K_DECAYS_KEY = "decays";

            /** @brief Names the member that states the rate a warmup starts a rule's group at. */
            constexpr std::string_view K_WARMUP_INITIAL_LR_KEY = "warmup_initial_lr";

            /** @brief Lists the keys an entry of the array may carry. */
            constexpr std::string_view K_KEYS[] = {
                K_MATCH_KEY, K_LR_SCALE_KEY, K_WEIGHT_DECAY_KEY, K_DECAYS_KEY,
                K_WARMUP_INITIAL_LR_KEY,
            };

            /** @brief Reads one entry of the array, named @p where; an allocation throw escapes. */
            [[nodiscard]] Result<GroupRule> read_rule(const Config::Value& entry,
                                                      const std::string& where)
            {
                const Config::SectionReader reader(entry, where);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

                GroupRule rule;
                SA_TRY_ASSIGN(const Config::Value* const match, reader.find(K_MATCH_KEY));
                SA_TRY_ASSIGN(const std::string* const pattern,
                              Config::read_string(*match, reader.member(K_MATCH_KEY)));
                rule.match = *pattern;

                if (reader.has(K_LR_SCALE_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_LR_SCALE_KEY));
                    SA_TRY_ASSIGN(rule.group.lr_scale,
                                  Config::read_real(*member, reader.member(K_LR_SCALE_KEY)));
                }

                if (reader.has(K_WEIGHT_DECAY_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member,
                                  reader.find(K_WEIGHT_DECAY_KEY));
                    SA_TRY_ASSIGN(rule.group.weight_decay,
                                  Config::read_real(*member, reader.member(K_WEIGHT_DECAY_KEY)));
                    rule.group.override_decay = true;
                }

                if (reader.has(K_WARMUP_INITIAL_LR_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member,
                                  reader.find(K_WARMUP_INITIAL_LR_KEY));
                    SA_TRY_ASSIGN(rule.group.warmup_initial_lr,
                                  Config::read_real(*member,
                                                    reader.member(K_WARMUP_INITIAL_LR_KEY)));
                }

                if (reader.has(K_DECAYS_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_DECAYS_KEY));
                    SA_TRY_ASSIGN(rule.group.decays,
                                  member->as_bool(reader.member(K_DECAYS_KEY)));
                }

                return rule;
            }

            /** @brief Reads every entry of @p section; an allocation throw escapes. */
            [[nodiscard]] Result<std::vector<GroupRule>> read_rules(const Config::Value& section,
                                                                    std::string_view context)
            {
                SA_TRY_ASSIGN(const std::vector<Config::Value>* const entries,
                              Config::read_array(section, context));

                std::vector<GroupRule> rules;
                rules.reserve(entries->size());
                for (std::size_t index = 0; index < entries->size(); ++index)
                {
                    SA_TRY_ASSIGN(GroupRule rule,
                                  read_rule((*entries)[index], Config::entry_of(context, index)));
                    rules.push_back(std::move(rule));
                }

                return rules;
            }
        } // namespace

        Status check_group_rules(SushiRuntime::span<const GroupRule> rules) noexcept
        {
            for (std::size_t index = 0; index < rules.size(); ++index)
            {
                SA_TRY(SA_ANNOTATE(Optim::check_name_pattern(rules[index].match, "its 'match'"),
                                   "Parameter group rule {}", index));
                SA_TRY(SA_ANNOTATE(Optim::check_parameter_group(rules[index].group, index + 1),
                                   "Parameter group rule {}", index));
            }

            return Status();
        }

        Result<std::unique_ptr<PatternGroupAssigner>> PatternGroupAssigner::make(
            std::vector<GroupRule> rules) noexcept
        {
            SA_TRY(check_group_rules(
                SushiRuntime::span<const GroupRule>(rules.data(), rules.size())));

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&rules]()
            {
                return std::unique_ptr<PatternGroupAssigner>(
                    new PatternGroupAssigner(std::move(rules)));
            });
        }

        PatternGroupAssigner::PatternGroupAssigner(std::vector<GroupRule> rules) noexcept
            : rules_(std::move(rules))
        {
        }

        Result<GroupAssignment> PatternGroupAssigner::assign(
            SushiRuntime::span<const ParameterBinding> bindings) const noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                [this, bindings]() -> Result<GroupAssignment>
            {
                GroupAssignment assignment;
                assignment.groups.reserve(rules_.size() + 1);
                assignment.groups.emplace_back();
                for (const GroupRule& rule : rules_)
                    assignment.groups.push_back(rule.group);

                std::vector<std::size_t> taken(rules_.size(), 0);
                assignment.group_of.reserve(bindings.size());
                for (const ParameterBinding& binding : bindings)
                {
                    std::size_t rule = 0;
                    while (rule < rules_.size()
                           && !Optim::matches_name_pattern(rules_[rule].match, binding.name))
                        ++rule;

                    if (rule == rules_.size())
                    {
                        assignment.group_of.push_back(K_UNMATCHED_GROUP);
                        continue;
                    }

                    ++taken[rule];
                    assignment.group_of.push_back(static_cast<std::uint32_t>(rule + 1));
                }

                for (std::size_t rule = 0; rule < rules_.size(); ++rule)
                {
                    SA_FAIL_IF(taken[rule] == 0, StatusCode::InvalidDescription,
                               "Parameter group rule {} ('{}') takes no parameter of the model: "
                               "no name matches it, or an earlier rule takes every name that "
                               "does",
                               rule, rules_[rule].match);
                }

                return assignment;
            });
        }

        SushiRuntime::span<const GroupRule> PatternGroupAssigner::rules() const noexcept
        {
            return SushiRuntime::span<const GroupRule>(rules_.data(), rules_.size());
        }

        Config::Value without_warmup_starts(const Config::Value& section) noexcept
        {
            const auto rules = section.as_array("parameter_groups");
            if (!rules.has_value())
                return section;

            std::vector<Config::Value> kept;
            kept.reserve(rules.value().size());
            for (const Config::Value& rule : rules.value())
                kept.push_back(rule.without(K_WARMUP_INITIAL_LR_KEY));

            return Config::Value::array(std::move(kept));
        }

        Result<std::unique_ptr<ParameterGroupAssigner>> make_pattern_assigner(
            const Config::Value& section, std::string_view context) noexcept
        {
            SA_TRY_ASSIGN(std::vector<GroupRule> rules,
                          SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                       [&section, context]()
            {
                return read_rules(section, context);
            }));

            SA_TRY_ASSIGN(std::unique_ptr<PatternGroupAssigner> made,
                          PatternGroupAssigner::make(std::move(rules)));
            std::unique_ptr<ParameterGroupAssigner> base = std::move(made);
            return std::move(base);
        }

    } // namespace Train
} // namespace SushiAI
