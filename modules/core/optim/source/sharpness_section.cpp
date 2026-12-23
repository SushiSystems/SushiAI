/**************************************************************************/
/* sharpness_section.cpp                                                  */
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
 * @file sharpness_section.cpp
 * @brief Implements the reader of the "sam" value of a training file.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/sharpness_section.hpp>

#include <iterator>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the member that states the radius. */
            constexpr std::string_view K_RHO_KEY = "rho";

            /** @brief Names the member that asks for ASAM's scaled perturbation. */
            constexpr std::string_view K_ADAPTIVE_KEY = "adaptive";

            /** @brief Lists the keys the object may carry. */
            constexpr std::string_view K_KEYS[] = {K_RHO_KEY, K_ADAPTIVE_KEY};

            /** @brief Reads an object; an allocation throw escapes. */
            [[nodiscard]] Result<SharpnessOptions> read_options(const Config::Value& section)
            {
                const Config::SectionReader reader(section, K_SHARPNESS_SECTION);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

                SharpnessOptions options;
                SA_TRY(reader.read_optional(K_RHO_KEY, options.rho));
                SA_TRY(reader.read_optional(K_ADAPTIVE_KEY, options.adaptive));
                SA_TRY(check_sharpness_options(options));
                return options;
            }
        } // namespace

        Result<std::optional<SharpnessOptions>> read_sharpness_section(
            const Config::Value& section) noexcept
        {
            return Detail::guard_value(Detail::SeamPhase::Allocate,
                                       [&]() -> Result<std::optional<SharpnessOptions>>
            {
                if (section.is_null())
                    return std::optional<SharpnessOptions>();

                SA_TRY_ASSIGN(const SharpnessOptions options, read_options(section));
                return std::optional<SharpnessOptions>(options);
            });
        }
    } // namespace Optim
} // namespace SushiAI
