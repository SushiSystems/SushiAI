/**************************************************************************/
/* tta_config.cpp                                                         */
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
 * @file tta_config.cpp
 * @brief Implements the checks and the view sizes of test-time augmentation.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#include <SushiAI/vision/inference/tta_config.hpp>

#include <algorithm>
#include <cmath>

#include <SushiAI/failure/check.hpp>

namespace SushiAI
{
    namespace Vision::Inference
    {
        std::size_t count_views(const TTAConfig& config) noexcept
        {
            return config.scales.size() * (config.horizontal_flip ? 2u : 1u);
        }

        Status check_tta_config(const TTAConfig& config) noexcept
        {
            SA_FAIL_IF(config.scales.empty(), StatusCode::InvalidDescription,
                       "test-time augmentation needs at least one scale");
            for (const float scale : config.scales)
            {
                SA_FAIL_IF(!(std::isfinite(scale) && scale > 0.0f),
                           StatusCode::InvalidDescription,
                           "a view scale is a finite number above 0; got {}", scale);
            }
            SA_FAIL_IF(config.stride < 1, StatusCode::InvalidDescription,
                       "the stride of the view sizes is at least 1; got {}", config.stride);
            return Status();
        }

        Imaging::ImageSize scaled_view_size(Imaging::ImageSize base, float scale,
                                            std::int32_t stride) noexcept
        {
            if (scale == 1.0f)
                return base;

            const auto side = [scale, stride](std::int32_t length)
            {
                const double strides = std::round(static_cast<double>(length) * scale / stride);
                return static_cast<std::int32_t>(std::max(strides, 1.0)) * stride;
            };
            return Imaging::ImageSize{side(base.height), side(base.width)};
        }

    } // namespace Vision::Inference
} // namespace SushiAI
