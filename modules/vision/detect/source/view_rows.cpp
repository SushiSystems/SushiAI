/**************************************************************************/
/* view_rows.cpp                                                          */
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
 * @file view_rows.cpp
 * @brief Implements the reading of the rows of several views.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include "view_rows.hpp"

#include <algorithm>
#include <cstddef>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/detection_row.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Detail
    {
        Status check_view_rows(SushiRuntime::span<const std::vector<float>> views)
        {
            for (const std::vector<float>& view : views)
            {
                SA_FAIL_IF(view.size() % K_DETECTION_VALUES != 0, StatusCode::InvalidDescription,
                           "a view of {} values holds no whole rows of {}", view.size(),
                           K_DETECTION_VALUES);
            }
            return Status();
        }

        std::vector<const float*> list_view_rows(
            SushiRuntime::span<const std::vector<float>> views, float threshold)
        {
            std::vector<const float*> rows;
            for (const std::vector<float>& view : views)
            {
                for (std::size_t at = 0; at < view.size(); at += K_DETECTION_VALUES)
                {
                    if (view[at + K_DETECTION_SCORE] > threshold)
                        rows.push_back(view.data() + at);
                }
            }
            std::stable_sort(rows.begin(), rows.end(), [](const float* left, const float* right)
            {
                return left[K_DETECTION_SCORE] > right[K_DETECTION_SCORE];
            });
            return rows;
        }

    } // namespace Vision::Detect::Detail
} // namespace SushiAI
