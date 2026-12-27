/**************************************************************************/
/* box_format.cpp                                                         */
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
 * @file box_format.cpp
 * @brief Implements the two box conversions, between corners and centre with size.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/box_format.md
 */

#include <SushiAI/vision/detect/box_format.hpp>

#include <SushiAI/failure/check.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        namespace
        {
            /** @brief Stops the process unless both arrays hold the same whole number of boxes. */
            void require_same_boxes(std::size_t boxes, std::size_t converted) noexcept
            {
                SA_FATAL_IF(boxes % K_BOX_VALUES != 0 || boxes != converted,
                            "a box conversion writes [N, 4] values for [N, 4]; got {} for {}",
                            converted, boxes);
            }
        } // namespace

        void xyxy_to_xywh(SushiRuntime::span<const float> boxes,
                          SushiRuntime::span<float> converted) noexcept
        {
            require_same_boxes(boxes.size(), converted.size());

            // Axis by axis: the low and the high corner of an axis sit two values apart.
            for (std::size_t low = 0; low < boxes.size(); low += low % 2 == 0 ? 1 : 3)
            {
                const float first = boxes[low];
                const float last = boxes[low + 2];
                converted[low] = 0.5f * (first + last);
                converted[low + 2] = last - first;
            }
        }

        void xywh_to_xyxy(SushiRuntime::span<const float> boxes,
                          SushiRuntime::span<float> converted) noexcept
        {
            require_same_boxes(boxes.size(), converted.size());

            for (std::size_t centre = 0; centre < boxes.size(); centre += centre % 2 == 0 ? 1 : 3)
            {
                const float middle = boxes[centre];
                const float half = 0.5f * boxes[centre + 2];
                converted[centre] = middle - half;
                converted[centre + 2] = middle + half;
            }
        }

    } // namespace Vision::Detect
} // namespace SushiAI
