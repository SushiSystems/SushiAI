/**************************************************************************/
/* yolox_loss_settings.cpp                                                */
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
 * @file yolox_loss_settings.cpp
 * @brief Implements the reading of the factors of the YOLOX loss.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/yolox_loss_settings.hpp>

#include <cmath>
#include <string>

#include <SushiAI/config/section_reader.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Names the section in a diagnostic; every refusal starts with it. */
        constexpr std::string_view K_SECTION = "objective";
    } // namespace

    Status validate_yolox_loss_settings(const YoloxLossSettings& settings) noexcept
    {
        SA_FAIL_IF(!std::isfinite(settings.box_gain) || !(settings.box_gain > 0.0f),
                   StatusCode::InvalidDescription, "{} must be above 0; got {}",
                   Config::member_of(K_SECTION, K_YOLOX_LOSS_KEYS[0]), settings.box_gain);
        SA_FAIL_IF(settings.l1_epochs < 0, StatusCode::InvalidDescription,
                   "{} must not be below 0; got {}",
                   Config::member_of(K_SECTION, K_YOLOX_LOSS_KEYS[1]), settings.l1_epochs);
        return Status();
    }

    Result<YoloxLossSettings> read_yolox_loss_settings(const Config::Value& attributes) noexcept
    {
        const Config::SectionReader reader(attributes, K_SECTION);
        SA_TRY(reader.check_object());

        YoloxLossSettings result;
        if (reader.has(K_YOLOX_LOSS_KEYS[0]))
        {
            SA_TRY_ASSIGN(const Config::Value* const gain, reader.find(K_YOLOX_LOSS_KEYS[0]));
            SA_TRY_ASSIGN(result.box_gain,
                          Config::read_float32(*gain, reader.member(K_YOLOX_LOSS_KEYS[0])));
        }
        if (reader.has(K_YOLOX_LOSS_KEYS[1]))
        {
            const std::string where = reader.member(K_YOLOX_LOSS_KEYS[1]);
            SA_TRY_ASSIGN(const Config::Value* const epochs,
                          reader.find_of(K_YOLOX_LOSS_KEYS[1], Config::Kind::Int));
            SA_TRY_ASSIGN(result.l1_epochs, epochs->as_int(where));
        }

        SA_TRY(validate_yolox_loss_settings(result));
        return result;
    }

} // namespace SushiAI::Vision::Training
