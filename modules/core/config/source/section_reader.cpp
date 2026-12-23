/**************************************************************************/
/* section_reader.cpp                                                     */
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
 * @file section_reader.cpp
 * @brief Implements the readers of one object of a configuration document that return a status.
 * @author Mustafa Garip
 */

#include <SushiAI/config/section_reader.hpp>

#include <charconv>
#include <cmath>
#include <limits>

namespace SushiAI
{
    namespace Config
    {
        std::string member_of(std::string_view where, std::string_view key) noexcept
        {
            std::string text(where);
            text += " '";
            text.append(key.data(), key.size());
            text += "'";
            return text;
        }

        std::string entry_of(std::string_view where, std::size_t index) noexcept
        {
            return std::string(where) + " entry " + std::to_string(index);
        }

        std::string list_quoted(KeySpan items) noexcept
        {
            std::string text;
            for (const std::string_view item : items)
            {
                text += text.empty() ? "'" : ", '";
                text.append(item.data(), item.size());
                text += "'";
            }
            return text;
        }

        Result<double> read_real(const Value& member, std::string_view where) noexcept
        {
            return member.as_real(where);
        }

        Result<std::int64_t> read_whole(const Value& member, std::string_view where) noexcept
        {
            return member.as_int(where);
        }

        Result<float> read_float32(const Value& member, std::string_view where) noexcept
        {
            SA_TRY_ASSIGN(const double wide, read_real(member, where));

            // From half a step past the largest float32 on, rounding to nearest gives infinity.
            using Limits = std::numeric_limits<float>;
            const double overflow = static_cast<double>(Limits::max()) +
                                    std::ldexp(1.0, Limits::max_exponent - Limits::digits - 1);
            SA_FAIL_IF(!std::isfinite(wide) || std::fabs(wide) >= overflow,
                       StatusCode::InvalidDescription,
                       "{} is {}, which float32 does not hold as a finite value", where, wide);
            return static_cast<float>(wide);
        }

        Value float32_value(float value) noexcept
        {
            // The shortest float32 decimal is at most 9 digits plus sign, point and exponent.
            char digits[32];
            const std::to_chars_result end = std::to_chars(digits, digits + sizeof(digits), value);

            double wide = static_cast<double>(value);
            static_cast<void>(std::from_chars(digits, end.ptr, wide));
            return Value::real(wide);
        }

        Result<const std::string*> read_string(const Value& member, std::string_view where) noexcept
        {
            SA_TRY_ASSIGN(const std::string& text, member.as_string(where));
            return &text;
        }

        Result<const std::vector<Value>*> read_array(const Value& member, std::string_view where) noexcept
        {
            SA_TRY_ASSIGN(const std::vector<Value>& entries, member.as_array(where));
            return &entries;
        }

        SectionReader::SectionReader(const Value& section, std::string_view where) noexcept
            : section_(&section), where_(where)
        {

        }

        Status SectionReader::check_object() const noexcept
        {
            SA_FAIL_IF(section_->kind() != Kind::Object, StatusCode::InvalidDescription,
                       "{} must be an object, but it is {}", where_,
                       kind_name(section_->kind()));
            return Status();
        }

        Status SectionReader::check_keys(KeySpan allowed) const noexcept
        {
            return section_->reject_unknown_keys(where_, allowed);
        }

        Status SectionReader::check_type(std::string_view key, std::string_view expected,
                                         std::string_view what) const noexcept
        {
            if (!section_->has(key))
                return Status();

            const std::string where = member(key);
            SA_TRY_ASSIGN(const Value& member_value, section_->at(key, where));
            SA_TRY_ASSIGN(const std::string* const stated, read_string(member_value, where));
            SA_FAIL_IF(*stated != expected, StatusCode::InvalidDescription,
                       "{} is '{}'; {} states '{}'", where, *stated, what, expected);
            return Status();
        }

        bool SectionReader::has(std::string_view key) const noexcept
        {
            return section_->has(key);
        }

        std::string SectionReader::member(std::string_view key) const noexcept
        {
            return member_of(where_, key);
        }

        Result<const Value*> SectionReader::find(std::string_view key) const noexcept
        {
            SA_FAIL_IF(!section_->has(key), StatusCode::InvalidDescription,
                       "{} has no '{}', a required key that is absent", where_, key);
            SA_TRY_ASSIGN(const Value& found, section_->at(key, where_));
            return &found;
        }

        Result<const Value*> SectionReader::find_of(std::string_view key, Kind kind) const noexcept
        {
            SA_TRY_ASSIGN(const Value* const found, find(key));
            SA_FAIL_IF(found->kind() != kind, StatusCode::InvalidDescription,
                       "{} must be {}, but it is {}", member(key), kind_name(kind),
                       kind_name(found->kind()));
            return found;
        }

        Status SectionReader::require(std::string_view key) const noexcept
        {
            return find(key).status();
        }

        Status SectionReader::read_required(std::string_view key, double& value) const noexcept
        {
            SA_TRY(require(key));
            return read_optional(key, value);
        }

        Status SectionReader::read_required(std::string_view key,
                                            std::int64_t& value) const noexcept
        {
            SA_TRY(require(key));
            return read_optional(key, value);
        }

        Status SectionReader::read_optional(std::string_view key,
                                            std::string& value) const noexcept
        {
            if (!has(key))
                return Status();

            SA_TRY_ASSIGN(const Value* const found, find(key));
            const std::string where = member(key);
            SA_TRY_ASSIGN(const std::string* const stated, read_string(*found, where));
            value = *stated;
            return Status();
        }

        Status SectionReader::read_count(std::string_view key, std::int64_t& value) const noexcept
        {
            if (!has(key))
                return Status();

            SA_TRY(read_optional(key, value));
            SA_FAIL_IF(value < 0, StatusCode::InvalidDescription,
                       "{} must be zero or more, but it is {}", member(key), value);
            return Status();
        }

        Status SectionReader::read_positive(std::string_view key,
                                            std::int64_t& value) const noexcept
        {
            if (!has(key))
                return Status();

            SA_TRY(read_optional(key, value));
            SA_FAIL_IF(value < 1, StatusCode::InvalidDescription,
                       "{} must be positive, but it is {}", member(key), value);
            return Status();
        }

        Status SectionReader::read_optional(std::string_view key, bool& value) const noexcept
        {
            if (!has(key))
                return Status();

            SA_TRY_ASSIGN(const Value* const found, find(key));
            SA_TRY_ASSIGN(value, found->as_bool(member(key)));
            return Status();
        }

        Status SectionReader::read_optional(std::string_view key, double& value) const noexcept
        {
            if (!has(key))
                return Status();

            SA_TRY_ASSIGN(const Value* const found, find(key));
            SA_TRY_ASSIGN(value, read_real(*found, member(key)));
            return Status();
        }

        Status SectionReader::read_optional(std::string_view key, float& value) const noexcept
        {
            if (!has(key))
                return Status();

            SA_TRY_ASSIGN(const Value* const found, find(key));
            SA_TRY_ASSIGN(value, read_float32(*found, member(key)));
            return Status();
        }

        Status SectionReader::read_optional(std::string_view key, std::int64_t& value) const noexcept
        {
            if (!has(key))
                return Status();

            SA_TRY_ASSIGN(const Value* const found, find(key));
            SA_TRY_ASSIGN(value, read_whole(*found, member(key)));
            return Status();
        }

        Status SectionReader::read_optional(std::string_view key,
                                            std::int32_t& value) const noexcept
        {
            std::int64_t wide = value;
            SA_TRY(read_optional(key, wide));

            using Limits = std::numeric_limits<std::int32_t>;
            SA_FAIL_IF(wide < Limits::min() || wide > Limits::max(),
                       StatusCode::InvalidDescription, "{} is {}, which 32 bits do not hold",
                       member(key), wide);
            value = static_cast<std::int32_t>(wide);
            return Status();
        }

    } // namespace Config
} // namespace SushiAI
