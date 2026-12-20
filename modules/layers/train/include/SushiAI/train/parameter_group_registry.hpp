/**************************************************************************/
/* parameter_group_registry.hpp                                           */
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
 * @file parameter_group_registry.hpp
 * @brief Declares the assigners a training file may name and the reader of its 'parameter_groups'.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <memory>
#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/layer_decay_assigner.hpp>
#include <SushiAI/train/mup_assigner.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/role_group_assigner.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the 'parameter_groups' value of a training file in a diagnostic. */
        inline constexpr std::string_view K_PARAMETER_GROUPS_SECTION = "parameter_groups";

        /**
         * @brief Builds one assigner from a 'parameter_groups' object.
         * @param section The object; the factory refuses a key it does not know.
         * @param context What to call the section in a diagnostic.
         * @return The assigner, never null, or the failure that refused the object.
         */
        using GroupAssignerFactory = Result<std::unique_ptr<ParameterGroupAssigner>> (*)(
            const Config::Value& section, std::string_view context);

        /** @brief One row of @ref K_GROUP_ASSIGNER_REGISTRY. */
        struct GroupAssignerEntry
        {
            /** @brief The "type" a 'parameter_groups' object spells. */
            std::string_view type;

            /** @brief What builds it. */
            GroupAssignerFactory make;
        };

        /** @brief Lists the assigners a 'parameter_groups' object may name, by type. */
        inline constexpr std::array<GroupAssignerEntry, 3> K_GROUP_ASSIGNER_REGISTRY = {{
            {K_ROLE_GROUPS_TYPE, &make_role_assigner},
            {K_LAYER_DECAY_GROUPS_TYPE, &make_layer_decay_assigner},
            {K_MUP_GROUPS_TYPE, &make_mup_assigner},
        }};

        /**
         * @brief Builds the assigner the 'parameter_groups' value of a training file states.
         * @param section Null gives a RoleGroupAssigner, an array a PatternGroupAssigner over
         *                its rules, and an object the assigner its "type" names.
         * @return The assigner, never null, or InvalidDescription for another kind of value,
         *         for a type no row holds, or for what the factory of the type refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<ParameterGroupAssigner>> read_parameter_groups(
            const Config::Value& section) noexcept;

    } // namespace Train
} // namespace SushiAI
