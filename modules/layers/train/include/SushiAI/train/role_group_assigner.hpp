/**************************************************************************/
/* role_group_assigner.hpp                                                */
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
 * @file role_group_assigner.hpp
 * @brief Declares the assigner that splits the parameters that decay from those that do not.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/training_graph.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the type a 'parameter_groups' object states for a RoleGroupAssigner. */
        inline constexpr std::string_view K_ROLE_GROUPS_TYPE = "role";

        /** @brief Holds the group of the parameters whose role takes weight decay. */
        inline constexpr std::uint32_t K_DECAYED_ROLE_GROUP = 0;

        /** @brief Holds the group of the parameters whose role takes no weight decay. */
        inline constexpr std::uint32_t K_UNDECAYED_ROLE_GROUP = 1;

        /** @brief Puts every weight in a group that decays and every other role in one without. */
        class RoleGroupAssigner final : public ParameterGroupAssigner
        {
            public:
                /**
                 * @brief Returns two groups and, per binding, the one takes_weight_decay() of
                 *        its role names.
                 * @return The assignment, or the failure of an allocation.
                 */
                [[nodiscard]] Result<GroupAssignment> assign(
                    SushiRuntime::span<const ParameterBinding> bindings) const noexcept override;
        };

        /**
         * @brief Builds a RoleGroupAssigner from a 'parameter_groups' object.
         * @param section The object; "type" is its only key.
         * @param context What to call the section in a diagnostic.
         * @return The assigner, or InvalidDescription for a key the object does not have.
         */
        [[nodiscard]] Result<std::unique_ptr<ParameterGroupAssigner>> make_role_assigner(
            const Config::Value& section, std::string_view context) noexcept;

    } // namespace Train
} // namespace SushiAI
