/**************************************************************************/
/* pattern_group_assigner.hpp                                             */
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
 * @file pattern_group_assigner.hpp
 * @brief Declares the assigner that sorts parameters by ordered patterns of their names.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/training_graph.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Holds the group of the parameters no rule of a PatternGroupAssigner takes. */
        inline constexpr std::uint32_t K_UNMATCHED_GROUP = 0;

        /** @brief Holds a pattern of parameter names and the group of the names it takes. */
        struct GroupRule
        {
            /** @brief The pattern, as Optim::matches_name_pattern() reads it. */
            std::string match;

            /** @brief The group of the parameters the rule takes. */
            Optim::ParameterGroup group;
        };

        /**
         * @brief Checks every rule of @p rules.
         * @return InvalidDescription, naming the rule by its index, for an empty pattern or for a
         *         group check_parameter_group() refuses.
         */
        [[nodiscard]] Status check_group_rules(SushiRuntime::span<const GroupRule> rules) noexcept;

        /** @brief Gives each parameter the group of the first rule its name matches. */
        class PatternGroupAssigner final : public ParameterGroupAssigner
        {
            public:
                /**
                 * @brief Builds an assigner over @p rules, in the order they are tried.
                 * @return The assigner, or the refusal of check_group_rules().
                 */
                [[nodiscard]] static Result<std::unique_ptr<PatternGroupAssigner>> make(
                    std::vector<GroupRule> rules) noexcept;

                /**
                 * @brief Returns K_UNMATCHED_GROUP, which changes nothing, then one group per rule.
                 * @return The assignment, or InvalidDescription for a rule that takes no
                 *         parameter of @p bindings.
                 */
                [[nodiscard]] Result<GroupAssignment> assign(
                    SushiRuntime::span<const ParameterBinding> bindings) const noexcept override;

                /** @brief Returns the rules, in the order they are tried. */
                [[nodiscard]] SushiRuntime::span<const GroupRule> rules() const noexcept;

            private:
                /** @brief Takes rules check_group_rules() accepted. */
                explicit PatternGroupAssigner(std::vector<GroupRule> rules) noexcept;

                /** @brief Holds the rules, in the order they are tried. */
                std::vector<GroupRule> rules_;
        };

        /**
         * @brief Builds a PatternGroupAssigner from a 'parameter_groups' array.
         * @param section The array; each entry states "match" and may state "lr_scale",
         *                "weight_decay", which then overrides the optimizer's, "decays" and
         *                "warmup_initial_lr".
         * @param context What to call the section in a diagnostic.
         * @return The assigner, or InvalidDescription for an entry it cannot read.
         */
        [[nodiscard]] Result<std::unique_ptr<ParameterGroupAssigner>> make_pattern_assigner(
            const Config::Value& section, std::string_view context) noexcept;

        /**
         * @brief Returns a 'parameter_groups' value with no rule stating a "warmup_initial_lr",
         *        for a run that ramps nothing.
         * @return @p section as it is when it is not an array of rules.
         */
        [[nodiscard]] Config::Value without_warmup_starts(const Config::Value& section) noexcept;

    } // namespace Train
} // namespace SushiAI
