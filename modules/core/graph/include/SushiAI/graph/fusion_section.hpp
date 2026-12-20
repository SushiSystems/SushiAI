/**************************************************************************/
/* fusion_section.hpp                                                     */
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
 * @file fusion_section.hpp
 * @brief Declares the reader of the "fusion" value of a training file.
 * @author Mustafa Garip
 */

#pragma once

#include <string_view>
#include <vector>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/fusion.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /** @brief Names the key of a training file that states what the fusion pass may do. */
        inline constexpr std::string_view K_FUSION_SECTION = "fusion";

        /**
         * @struct FusionSection
         * @brief Holds what the "fusion" value of a training file states.
         */
        struct FusionSection
        {
            /** @brief Holds whether the pass fuses at all. */
            bool enabled = true;

            /** @brief Lists the catalog entries the pass leaves unmatched, in file order. */
            std::vector<FusedForm> disabled;

            /**
             * @brief Returns the options of a fusion pass that does what this section states.
             * @return Options whose disabled list views this section, which must outlive them.
             */
            [[nodiscard]] FusionOptions options() const noexcept;
        };

        /**
         * @brief Reads the "fusion" value of a training file.
         * @param section Null, a boolean, or an object with "enabled" and "disabled", a list
         *                of names as fused_form_name spells them.
         * @return Every form enabled for null; InvalidDescription for another kind, a key the
         *         object does not have, a name that is no fused form, or a form named twice.
         */
        [[nodiscard]] Result<FusionSection> read_fusion_section(
            const Config::Value& section) noexcept;

    } // namespace Graph
} // namespace SushiAI
