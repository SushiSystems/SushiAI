/**************************************************************************/
/* freeze_rules.hpp                                                       */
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
 * @file freeze_rules.hpp
 * @brief Declares the freeze rules of a training file and applies them to a model.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Holds which parameters one rule freezes, and until which epoch. */
        struct FreezeRule
        {
            /** @brief Names the parameters, as a whole-name pattern with '*' wildcards. */
            std::string match;

            /** @brief Holds the first epoch the parameters train in; empty freezes them always. */
            std::optional<std::int32_t> until_epoch;

            /** @brief Counts the updates the thawed parameters ramp their rate up over. */
            std::int64_t unfreeze_warmup_steps = 0;
        };

        /**
         * @brief Reads the "freeze" list of a training file.
         * @param section An array of strings and of objects with "match" and, optionally,
         *                "until_epoch" and "unfreeze_warmup_steps"; null reads as no rule.
         * @param context What to call the section in a diagnostic.
         * @return The rules in file order, or InvalidDescription for an entry of another
         *         kind, an unknown key, an empty pattern or a number out of range.
         */
        [[nodiscard]] Result<std::vector<FreezeRule>> read_freeze_rules(
            const Config::Value& section, std::string_view context) noexcept;

        /** @brief Reports whether a rule of @p rules holds @p name frozen in epoch @p epoch. */
        [[nodiscard]] bool is_frozen_at(SushiRuntime::span<const FreezeRule> rules,
                                        std::string_view name, std::int64_t epoch) noexcept;

        /**
         * @brief Checks that each rule matches one of @p names.
         * @return InvalidDescription naming the first pattern that matches no name.
         */
        [[nodiscard]] Status check_freeze_rules_used(SushiRuntime::span<const FreezeRule> rules,
                                                     SushiRuntime::span<const std::string> names)
            noexcept;

        /**
         * @brief Freezes and thaws the parameters of @p model as epoch @p epoch states.
         * @pre @p model has been traced once, which declares the parameters the rules name.
         * @return Success, or InvalidDescription for a rule that names no parameter.
         */
        template<typename M>
        [[nodiscard]] Status apply_freeze_rules(M& model,
                                                SushiRuntime::span<const FreezeRule> rules,
                                                std::int64_t epoch) noexcept
        {
            std::vector<std::string> names;
            SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                            [&model, &names]() -> Status
            {
                NN::for_each_parameter(model, [&names](const std::string& name, NN::Parameter&)
                {
                    names.push_back(name);
                });
                return Status();
            }));
            SA_TRY(check_freeze_rules_used(
                rules, SushiRuntime::span<const std::string>(names.data(), names.size())));

            NN::for_each_parameter(model, [rules, epoch](const std::string& name,
                                                         NN::Parameter& parameter)
            {
                parameter.set_trainable(!is_frozen_at(rules, name, epoch));
            });

            return Status();
        }

    } // namespace Train
} // namespace SushiAI
