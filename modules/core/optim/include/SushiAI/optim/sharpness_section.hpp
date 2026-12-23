/**************************************************************************/
/* sharpness_section.hpp                                                  */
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
 * @file sharpness_section.hpp
 * @brief Declares the reader of the "sam" value of a training file.
 * @author Mustafa Garip
 */

#pragma once

#include <optional>
#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/sharpness_perturbation.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names the value of a training file that states a run's SAM. */
        inline constexpr std::string_view K_SHARPNESS_SECTION = "sam";

        /**
         * @brief Reads the "sam" value of a training file.
         * @param section Null, or an object of the keys "rho" and "adaptive".
         * @return The options it states, unset for a null section; InvalidDescription for
         *         another kind, an unknown key or options check_sharpness_options() refuses.
         */
        [[nodiscard]] Result<std::optional<SharpnessOptions>> read_sharpness_section(
            const Config::Value& section) noexcept;
    } // namespace Optim
} // namespace SushiAI
