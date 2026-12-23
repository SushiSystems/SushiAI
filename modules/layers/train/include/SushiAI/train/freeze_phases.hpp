/**************************************************************************/
/* freeze_phases.hpp                                                      */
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
 * @file freeze_phases.hpp
 * @brief Splits a run into the epochs between the thaws of its freeze rules.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/train/freeze_rules.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the epochs one compiled step trains: [first_epoch, end_epoch). */
        struct FreezePhase
        {
            std::int64_t first_epoch = 0; /**< The first epoch index of the data it trains. */
            std::int64_t end_epoch = 0;   /**< The epoch index after its last. */
        };

        /**
         * @brief Returns how many thaws of @p rules have happened by @p epoch.
         * @return Two epochs with equal counts freeze the same parameters.
         */
        [[nodiscard]] std::size_t freeze_stage_at(SushiRuntime::span<const FreezeRule> rules,
                                                  std::int64_t epoch) noexcept;

        /**
         * @brief Splits @p epochs epochs from @p first_epoch wherever a rule thaws.
         * @return The phases in order, one for rules that thaw nothing inside the range; or
         *         the failure of the allocation.
         */
        [[nodiscard]] Result<std::vector<FreezePhase>> plan_freeze_phases(
            SushiRuntime::span<const FreezeRule> rules, std::int64_t first_epoch,
            std::int64_t epochs) noexcept;

        /**
         * @brief Gives each slot a rule thawed a group whose rate warms up from its thaw.
         * @param epoch The epoch the step trains from; a rule thawed by then counts.
         * @param updates_per_epoch The updates of one epoch, which place a thaw in update count.
         * @param slots The trainable slots, whose group_id a warmed slot changes.
         * @param groups The groups the slots name; a warmed copy of a group is appended.
         * @return Success, or the failure of an allocation.
         */
        [[nodiscard]] Status add_thaw_warmup(SushiRuntime::span<const FreezeRule> rules,
                                             std::int64_t epoch,
                                             std::uint64_t updates_per_epoch,
                                             SushiRuntime::span<Optim::ParameterSlot> slots,
                                             std::vector<Optim::ParameterGroup>& groups) noexcept;

    } // namespace Train
} // namespace SushiAI
