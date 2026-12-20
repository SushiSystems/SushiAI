/**************************************************************************/
/* precision_section.cpp                                                  */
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
 * @file precision_section.cpp
 * @brief Implements the reader of the "precision" value of a training file.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/precision_section.hpp>

#include <algorithm>
#include <iterator>
#include <string>
#include <utility>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Maps the name a file gives a precision to the type it narrows to. */
            struct PrecisionRow
            {
                std::string_view name;    /**< Names the precision in a training file. */
                std::optional<DType> low; /**< Holds the narrow type; unset narrows none. */
            };

            /** @brief Lists every precision this build has. */
            constexpr PrecisionRow K_PRECISIONS[] = {
                {K_FP32_PRECISION, std::nullopt},
                {K_FP16_PRECISION, DType::Half},
            };

            /** @brief Names the member that states the precision of an object. */
            constexpr std::string_view K_TYPE_KEY = "type";

            /** @brief Names the member that states the loss scaling of an object. */
            constexpr std::string_view K_LOSS_SCALING_KEY = "loss_scaling";

            /** @brief Lists the keys an object may carry. */
            constexpr std::string_view K_KEYS[] = {K_TYPE_KEY, K_LOSS_SCALING_KEY};

            /** @brief Returns every name of K_PRECISIONS, each in quotes. */
            [[nodiscard]] std::string list_precisions()
            {
                std::string text;
                for (const PrecisionRow& row : K_PRECISIONS)
                {
                    text += text.empty() ? "\"" : ", \"";
                    text.append(row.name.data(), row.name.size());
                    text += "\"";
                }
                return text;
            }

            /**
             * @brief Finds the row @p name states.
             * @param where Names the value in the refusal.
             * @return The low type of the row, or InvalidDescription listing every name.
             */
            [[nodiscard]] Result<std::optional<DType>> find_low(const std::string& name,
                                                                std::string_view where)
            {
                const PrecisionRow* const found =
                    std::find_if(std::begin(K_PRECISIONS), std::end(K_PRECISIONS),
                                 [&name](const PrecisionRow& row) { return row.name == name; });
                SA_FAIL_IF(found == std::end(K_PRECISIONS), StatusCode::InvalidDescription,
                           "{} is '{}', which is no precision; this build has: {}", where, name,
                           list_precisions());
                return found->low;
            }

            /** @brief Reads a section that is not null; a SushiLog or allocation throw escapes. */
            [[nodiscard]] Result<PrecisionSection> read_stated(const Config::Value& section)
            {
                PrecisionSection read;
                if (section.kind() == Config::Kind::String)
                {
                    SA_TRY_ASSIGN(const std::string* const name,
                                  Config::read_string(section, K_PRECISION_SECTION));
                    SA_TRY_ASSIGN(read.low, find_low(*name, K_PRECISION_SECTION));
                    return read;
                }

                SA_FAIL_IF(section.kind() != Config::Kind::Object,
                           StatusCode::InvalidDescription,
                           "{} must be a string or an object, but it is {}", K_PRECISION_SECTION,
                           Config::kind_name(section.kind()));

                const Config::SectionReader reader(section, K_PRECISION_SECTION);
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));
                SA_TRY_ASSIGN(const Config::Value* const type,
                              reader.find_of(K_TYPE_KEY, Config::Kind::String));
                SA_TRY_ASSIGN(const std::string* const name,
                              Config::read_string(*type, reader.member(K_TYPE_KEY)));
                SA_TRY_ASSIGN(read.low, find_low(*name, reader.member(K_TYPE_KEY)));
                read.loss_scaling = section.at_or(K_LOSS_SCALING_KEY, Config::Value());
                return read;
            }
        } // namespace

        Result<PrecisionSection> read_precision_section(const Config::Value& section) noexcept
        {
            if (section.is_null())
                return PrecisionSection();

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                  [&section]() { return read_stated(section); });
        }

        std::string_view precision_name(const PrecisionSection& section) noexcept
        {
            const PrecisionRow* const found =
                std::find_if(std::begin(K_PRECISIONS), std::end(K_PRECISIONS),
                             [&section](const PrecisionRow& row)
                             {
                                 return row.low == section.low;
                             });
            return found == std::end(K_PRECISIONS) ? std::string_view("unnamed") : found->name;
        }

        Result<std::unique_ptr<PrecisionPolicy>> make_precision_policy(
            const PrecisionSection& section) noexcept
        {
            if (!section.low)
                return std::unique_ptr<PrecisionPolicy>();

            SA_TRY_ASSIGN(MixedPrecisionPolicy policy, MixedPrecisionPolicy::make(*section.low));
            return ::SushiAI::Detail::guard_value(
                ::SushiAI::Detail::SeamPhase::Allocate, [&policy]()
            {
                return std::unique_ptr<PrecisionPolicy>(
                    std::make_unique<MixedPrecisionPolicy>(std::move(policy)));
            });
        }

    } // namespace Graph
} // namespace SushiAI
