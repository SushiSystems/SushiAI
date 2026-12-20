/**************************************************************************/
/* group_section.hpp                                                      */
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
 * @file group_section.hpp
 * @brief Declares what the readers of a 'parameter_groups' section share.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <string_view>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/training_graph.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace Detail
        {
            /** @brief Names the key that states which assigner an object describes. */
            inline constexpr std::string_view K_GROUPS_TYPE_KEY = "type";

            /**
             * @brief Reads the member @p key of @p reader as a list of name patterns.
             * @return The patterns, empty when the section does not state the key, or
             *         InvalidDescription for a member that is no array of non-empty strings.
             */
            [[nodiscard]] Result<std::vector<std::string>> read_patterns(
                const Config::SectionReader& reader, std::string_view key);

            /**
             * @brief Checks that each of @p patterns matches the name of one of @p bindings.
             * @param where What to call the list of patterns in a diagnostic.
             * @return InvalidDescription naming the first pattern that matches no name.
             */
            [[nodiscard]] Status check_patterns_used(
                SushiRuntime::span<const std::string> patterns,
                SushiRuntime::span<const ParameterBinding> bindings, std::string_view where);

        } // namespace Detail
    } // namespace Train
} // namespace SushiAI
