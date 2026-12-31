/**************************************************************************/
/* labelled_boxes.cpp                                                     */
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
 * @file labelled_boxes.cpp
 * @brief Implements the check of the arrays of labelled boxes.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/detect/labelled_boxes.hpp>

#include <cstddef>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        Status check_labelled_boxes(const LabelledBoxes& rows) noexcept
        {
            std::size_t total = 0;
            for (const std::int64_t count : rows.counts)
            {
                SA_FAIL_IF(count < 0, StatusCode::InvalidDescription,
                           "labelled boxes take no negative count of rows; got {}", count);
                total += static_cast<std::size_t>(count);
            }

            SA_FAIL_IF(rows.boxes.size() != total * K_BOX_VALUES || rows.scores.size() != total
                           || rows.classes.size() != total,
                       StatusCode::InvalidDescription,
                       "labelled boxes of {} rows hold as many boxes, scores and classes; got {} "
                       "box values, {} scores and {} classes",
                       total, rows.boxes.size(), rows.scores.size(), rows.classes.size());
            return Status();
        }

    } // namespace Vision::Detect
} // namespace SushiAI
