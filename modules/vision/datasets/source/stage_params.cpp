/**************************************************************************/
/* stage_params.cpp                                                       */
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
 * @file stage_params.cpp
 * @brief Implements the typed reads with their range checks.
 * @author Mustafa Garip
 */

#include "stage_params.hpp"

#include <limits>

#include <SushiAI/config/section_reader.hpp>

namespace SushiAI::Vision::Datasets::Detail
{
    Result<float> StageParams::real(std::string_view key, float fallback) const noexcept
    {
        if (!section_->has(key))
            return fallback;

        SA_TRY_ASSIGN(const Config::Value& stated, section_->at(key, context_));
        return Config::read_float32(stated, Config::member_of(context_, key));
    }

    Result<std::int32_t> StageParams::whole(std::string_view key,
                                            std::int32_t fallback) const noexcept
    {
        if (!section_->has(key))
            return fallback;

        SA_TRY_ASSIGN(const Config::Value& stated, section_->at(key, context_));
        const std::string where = Config::member_of(context_, key);
        SA_TRY_ASSIGN(const std::int64_t wide, Config::read_whole(stated, where));
        SA_FAIL_IF(wide < std::numeric_limits<std::int32_t>::min() ||
                       wide > std::numeric_limits<std::int32_t>::max(),
                   StatusCode::InvalidDescription, "{} is {}, which int32 does not hold", where,
                   wide);
        return static_cast<std::int32_t>(wide);
    }

    Result<std::uint8_t> StageParams::byte(std::string_view key,
                                           std::uint8_t fallback) const noexcept
    {
        SA_TRY_ASSIGN(const std::int32_t stated, whole(key, fallback));
        SA_FAIL_IF(stated < 0 || stated > 255, StatusCode::InvalidDescription,
                   "{} is {}, which is no byte in [0, 255]", Config::member_of(context_, key),
                   stated);
        return static_cast<std::uint8_t>(stated);
    }

    Result<bool> StageParams::flag(std::string_view key, bool fallback) const noexcept
    {
        if (!section_->has(key))
            return fallback;

        SA_TRY_ASSIGN(const Config::Value& stated, section_->at(key, context_));
        return stated.as_bool(Config::member_of(context_, key));
    }

    Result<std::string> StageParams::word(std::string_view key,
                                          std::string_view fallback) const noexcept
    {
        if (!section_->has(key))
            return std::string(fallback);

        SA_TRY_ASSIGN(const Config::Value& stated, section_->at(key, context_));
        const std::string where = Config::member_of(context_, key);
        SA_TRY_ASSIGN(const std::string& word, stated.as_string(where));
        return std::string(word);
    }
} // namespace SushiAI::Vision::Datasets::Detail
