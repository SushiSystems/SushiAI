/**************************************************************************/
/* fusion_section.cpp                                                     */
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
 * @file fusion_section.cpp
 * @brief Implements the reader of the "fusion" value of a training file.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/fusion_section.hpp>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <string>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Names the member that states whether the pass fuses at all. */
            constexpr std::string_view K_ENABLED_KEY = "enabled";

            /** @brief Names the member that lists the forms the pass leaves unmatched. */
            constexpr std::string_view K_DISABLED_KEY = "disabled";

            /** @brief Lists the keys an object may carry. */
            constexpr std::string_view K_KEYS[] = {K_ENABLED_KEY, K_DISABLED_KEY};

            /**
             * @brief Reads the "disabled" list of @p reader into @p forms.
             * @return InvalidDescription for an entry that is no string, names no fused form,
             *         or names a form an earlier entry named.
             */
            [[nodiscard]] Status read_disabled(const Config::SectionReader& reader,
                                               std::vector<FusedForm>& forms)
            {
                const std::string where = reader.member(K_DISABLED_KEY);
                SA_TRY_ASSIGN(const Config::Value* const member, reader.find(K_DISABLED_KEY));
                SA_TRY_ASSIGN(const std::vector<Config::Value>* const entries,
                              Config::read_array(*member, where));

                for (std::size_t index = 0; index < entries->size(); ++index)
                {
                    const std::string entry = Config::entry_of(where, index);
                    SA_TRY_ASSIGN(const std::string* const name,
                                  Config::read_string((*entries)[index], entry));
                    const FusedForm form = fused_form_from_name(*name);
                    SA_FAIL_IF(form == FusedForm::None, StatusCode::InvalidDescription,
                               "{} is '{}', which is no fused form of this build", entry, *name);
                    SA_FAIL_IF(std::find(forms.begin(), forms.end(), form) != forms.end(),
                               StatusCode::InvalidDescription, "{} names '{}' a second time",
                               entry, *name);
                    forms.push_back(form);
                }

                return Status();
            }

            /** @brief Reads a section that is not null; an allocation throw escapes. */
            [[nodiscard]] Result<FusionSection> read_stated(const Config::Value& section)
            {
                FusionSection read;
                if (section.kind() == Config::Kind::Bool)
                {
                    SA_TRY_ASSIGN(read.enabled, section.as_bool(K_FUSION_SECTION));
                    return read;
                }

                SA_FAIL_IF(section.kind() != Config::Kind::Object,
                           StatusCode::InvalidDescription,
                           "{} must be a boolean or an object, but it is {}", K_FUSION_SECTION,
                           Config::kind_name(section.kind()));

                const Config::SectionReader reader(section, K_FUSION_SECTION);
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));
                if (reader.has(K_ENABLED_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const enabled,
                                  reader.find(K_ENABLED_KEY));
                    SA_TRY_ASSIGN(read.enabled,
                                  enabled->as_bool(reader.member(K_ENABLED_KEY)));
                }

                if (reader.has(K_DISABLED_KEY))
                {
                    SA_TRY(read_disabled(reader, read.disabled));
                }

                return read;
            }
        } // namespace

        FusionOptions FusionSection::options() const noexcept
        {
            FusionOptions made;
            made.enabled = enabled;
            made.disabled = SushiRuntime::span<const FusedForm>(disabled.data(), disabled.size());
            return made;
        }

        Result<FusionSection> read_fusion_section(const Config::Value& section) noexcept
        {
            if (section.is_null())
                return FusionSection();

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                  [&section]() { return read_stated(section); });
        }

    } // namespace Graph
} // namespace SushiAI
