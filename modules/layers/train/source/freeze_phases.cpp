/**************************************************************************/
/* freeze_phases.cpp                                                      */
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
 * @file freeze_phases.cpp
 * @brief Implements the split of a run at the thaws of its freeze rules and their warmup.
 * @author Mustafa Garip
 */

#include <SushiAI/train/freeze_phases.hpp>

#include <algorithm>
#include <string>
#include <SushiAI/optim/name_pattern.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Holds when a parameter thawed and the updates its rate warms up over. */
            struct Thaw
            {
                std::int64_t epoch = 0;        /**< The epoch it thawed at; 0 never held it. */
                std::uint64_t warmup_steps = 0; /**< The warmup of the rule that held it last. */
            };

            /** @brief Returns the latest thaw of @p name that has happened by @p epoch. */
            [[nodiscard]] Thaw latest_thaw(SushiRuntime::span<const FreezeRule> rules,
                                           const std::string& name, std::int64_t epoch) noexcept
            {
                Thaw latest;
                for (const FreezeRule& rule : rules)
                {
                    if (!rule.until_epoch || *rule.until_epoch > epoch
                        || !Optim::matches_name_pattern(rule.match, name))
                        continue;

                    const std::int64_t thawed = *rule.until_epoch;
                    const auto warmup = static_cast<std::uint64_t>(rule.unfreeze_warmup_steps);
                    if (thawed > latest.epoch
                        || (thawed == latest.epoch && warmup > latest.warmup_steps))
                        latest = Thaw{thawed, warmup};
                }

                return latest;
            }

            /** @brief Returns the index of @p warmed in @p groups, appending it when absent. */
            [[nodiscard]] std::uint32_t group_of(std::vector<Optim::ParameterGroup>& groups,
                                                 std::size_t stated,
                                                 const Optim::ParameterGroup& warmed)
            {
                for (std::size_t index = stated; index < groups.size(); ++index)
                {
                    const Optim::ParameterGroup& held = groups[index];
                    if (held.lr_scale == warmed.lr_scale
                        && held.weight_decay == warmed.weight_decay
                        && held.override_decay == warmed.override_decay
                        && held.decays == warmed.decays
                        && held.warmup_from_step == warmed.warmup_from_step
                        && held.warmup_steps == warmed.warmup_steps
                        && held.warmup_initial_lr == warmed.warmup_initial_lr
                        && held.warmup_momentum == warmed.warmup_momentum
                        && held.decay_scale == warmed.decay_scale)
                        return static_cast<std::uint32_t>(index);
                }

                groups.push_back(warmed);
                return static_cast<std::uint32_t>(groups.size() - 1);
            }
        } // namespace

        std::size_t freeze_stage_at(SushiRuntime::span<const FreezeRule> rules,
                                    std::int64_t epoch) noexcept
        {
            std::size_t thawed = 0;
            for (const FreezeRule& rule : rules)
            {
                if (rule.until_epoch && *rule.until_epoch <= epoch)
                    ++thawed;
            }

            return thawed;
        }

        Result<std::vector<FreezePhase>> plan_freeze_phases(
            SushiRuntime::span<const FreezeRule> rules, std::int64_t first_epoch,
            std::int64_t epochs) noexcept
        {
            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                [&]() -> std::vector<FreezePhase>
            {
                const std::int64_t end = first_epoch + epochs;
                std::vector<std::int64_t> cuts;
                for (const FreezeRule& rule : rules)
                {
                    if (rule.until_epoch && *rule.until_epoch > first_epoch
                        && *rule.until_epoch < end)
                        cuts.push_back(*rule.until_epoch);
                }
                std::sort(cuts.begin(), cuts.end());
                cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

                std::vector<FreezePhase> phases;
                std::int64_t from = first_epoch;
                for (const std::int64_t cut : cuts)
                {
                    phases.push_back(FreezePhase{from, cut});
                    from = cut;
                }
                phases.push_back(FreezePhase{from, end});
                return phases;
            });
        }

        Status add_thaw_warmup(SushiRuntime::span<const FreezeRule> rules, std::int64_t epoch,
                               std::uint64_t updates_per_epoch,
                               SushiRuntime::span<Optim::ParameterSlot> slots,
                               std::vector<Optim::ParameterGroup>& groups) noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                // Warmed copies follow the stated groups, so a stated group is never changed.
                const std::size_t stated = groups.size();
                for (Optim::ParameterSlot& slot : slots)
                {
                    const Thaw thaw = latest_thaw(rules, slot.name, epoch);
                    if (thaw.warmup_steps == 0)
                        continue;

                    SA_FAIL_IF(slot.group_id >= stated, StatusCode::InvalidDescription,
                               "'{}' names parameter group {}, and {} group(s) are stated",
                               slot.name, slot.group_id, stated);
                    Optim::ParameterGroup warmed = groups[slot.group_id];
                    warmed.warmup_from_step =
                        static_cast<std::uint64_t>(thaw.epoch) * updates_per_epoch;
                    warmed.warmup_steps = thaw.warmup_steps;
                    // A thawed parameter joins a running optimizer, so only its rate ramps.
                    warmed.warmup_initial_lr = 0.0;
                    warmed.warmup_momentum.reset();
                    slot.group_id = group_of(groups, stated, warmed);
                }

                return Status();
            });
        }

    } // namespace Train
} // namespace SushiAI
