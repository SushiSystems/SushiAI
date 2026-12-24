/**************************************************************************/
/* simota_config.hpp                                                      */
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
 * @file simota_config.hpp
 * @brief Declares SimOTAConfig, the settings of YOLOX's label assignment.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <cstdint>
#include <string_view>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        /** @brief Holds the settings of SimOTAAssigner; the defaults are YOLOX's. */
        struct SimOTAConfig
        {
            /** @brief Holds the half side of the central square of a truth, in cell strides. */
            float center_radius = 2.5f;

            /** @brief Holds how many of a truth's best IoUs their sum counts its matches from. */
            std::int64_t candidate_topk = 10;

            /** @brief Holds the factor of -log(IoU) in the cost. */
            float iou_weight = 3.0f;
        };

        /**
         * @brief Checks that @p config holds a radius above 0, a candidate count of at least 1
         *        and a finite IoU weight not below 0.
         * @param where Names the section in the message.
         * @return Success, or InvalidDescription naming the key that fails.
         */
        [[nodiscard]] Status validate_simota_config(const SimOTAConfig& config,
                                                    std::string_view where) noexcept;
    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
