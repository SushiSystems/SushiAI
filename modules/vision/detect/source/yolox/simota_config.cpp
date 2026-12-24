/**************************************************************************/
/* simota_config.cpp                                                      */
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
 * @file simota_config.cpp
 * @brief Implements the check of a SimOTA configuration.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/yolox/simota_config.hpp>

#include <cmath>
#include <string>

#include <SushiAI/config/section_reader.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        Status validate_simota_config(const SimOTAConfig& config, std::string_view where) noexcept
        {
            using Config::member_of;

            SA_FAIL_IF(!std::isfinite(config.center_radius) || !(config.center_radius > 0.0f),
                       StatusCode::InvalidDescription, "{} must be above 0; got {}",
                       member_of(where, "center_radius"), config.center_radius);
            SA_FAIL_IF(config.candidate_topk < 1, StatusCode::InvalidDescription,
                       "{} must be at least 1; got {}", member_of(where, "candidate_topk"),
                       config.candidate_topk);
            SA_FAIL_IF(!std::isfinite(config.iou_weight) || config.iou_weight < 0.0f,
                       StatusCode::InvalidDescription, "{} must be finite and not below zero; got {}",
                       member_of(where, "iou_weight"), config.iou_weight);
            return Status();
        }

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
