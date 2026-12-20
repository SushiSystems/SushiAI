/**************************************************************************/
/* slot_router.hpp                                                        */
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
 * @file slot_router.hpp
 * @brief Declares the rules that give each parameter slot to one part of a composite optimizer.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/parameter_slot.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names the key of a rule that states the pattern a name must match. */
        inline constexpr std::string_view K_SLOT_MATCH_KEY = "match";

        /** @brief Names the key of a rule that lists the patterns that keep a name out. */
        inline constexpr std::string_view K_SLOT_EXCLUDE_KEY = "exclude";

        /** @brief Names the key of a rule that states the least rank it takes. */
        inline constexpr std::string_view K_SLOT_MIN_RANK_KEY = "min_rank";

        /** @brief Every key read_slot_rule() reads. */
        inline constexpr std::array<std::string_view, 3> K_SLOT_RULE_KEYS = {
            K_SLOT_MATCH_KEY,
            K_SLOT_EXCLUDE_KEY,
            K_SLOT_MIN_RANK_KEY,
        };

        /**
         * @struct SlotRule
         * @brief Which parameter slots one part of a composite optimizer takes.
         */
        struct SlotRule
        {
            /** @brief The pattern a name must match, as matches_name_pattern() reads it. */
            std::string match = "*";

            /** @brief Patterns that keep a name out, whatever @ref match says. */
            std::vector<std::string> exclude;

            /** @brief The least rank of a slot's layer shape the rule takes. */
            std::int32_t min_rank = 0;
        };

        /** @brief Returns the rank of the layer shape of @p slot, or of its tensor if unstated. */
        [[nodiscard]] std::int32_t slot_layer_rank(const ParameterSlot& slot) noexcept;

        /** @brief Reports whether @p rule takes @p slot. */
        [[nodiscard]] bool takes_slot(const SlotRule& rule, const ParameterSlot& slot) noexcept;

        /**
         * @brief Checks the patterns and the rank of @p rule.
         * @param where What to call the rule in a diagnostic.
         * @return Success, or InvalidDescription for an empty pattern and for a negative rank.
         */
        [[nodiscard]] Status check_slot_rule(const SlotRule& rule,
                                             std::string_view where) noexcept;

        /**
         * @brief Reads a rule from the keys of K_SLOT_RULE_KEYS that @p entry states.
         * @param where What to call the entry in a diagnostic.
         * @return The rule, or InvalidDescription for a key of the wrong kind and for what
         *         check_slot_rule() refuses.
         */
        [[nodiscard]] Result<SlotRule> read_slot_rule(const Config::Value& entry,
                                                      std::string_view where) noexcept;

        /**
         * @brief Gives every slot to the first rule that takes it.
         * @return For each slot the index of its rule, or InvalidDescription for no rule, for
         *         a slot no rule takes and for a rule that takes no slot.
         */
        [[nodiscard]] Result<std::vector<std::size_t>> route_slots(
            SushiRuntime::span<const ParameterSlot> slots,
            SushiRuntime::span<const SlotRule> rules) noexcept;
    } // namespace Optim
} // namespace SushiAI
