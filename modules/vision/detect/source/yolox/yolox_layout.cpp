/**************************************************************************/
/* yolox_layout.cpp                                                       */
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
 * @file yolox_layout.cpp
 * @brief Implements the derivation of a YOLOX head's layout from its port extents.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/yolox/yolox_layout.hpp>

#include <cstddef>
#include <utility>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/detect/yolox/yolox_head_contract.hpp>

namespace SushiAI
{
    namespace Vision::Detect::Yolox
    {
        namespace
        {
            /** @brief Checks that @p port covers the images and the grid of @p classes. */
            [[nodiscard]] Status check_same_grid(const std::array<std::int64_t, 4>& classes,
                                                 const std::array<std::int64_t, 4>& port,
                                                 std::size_t level, const char* name)
            {
                SA_FAIL_IF(port[0] != classes[0] || port[1] != classes[1] || port[2] != classes[2],
                           StatusCode::InvalidDescription,
                           "YOLOX level {} has a {} port of {} images of {} by {}; its class port "
                           "has {} of {} by {}",
                           level, name, port[0], port[1], port[2], classes[0], classes[1],
                           classes[2]);
                return Status();
            }

            /** @brief Returns the grid of level @p level over an input of the given extents. */
            [[nodiscard]] Result<YoloxGrid> derive_grid(const YoloxPortExtents& ports,
                                                        std::size_t level,
                                                        std::int64_t image_height,
                                                        std::int64_t image_width)
            {
                const std::int64_t height = ports.classes[1];
                const std::int64_t width = ports.classes[2];
                SA_FAIL_IF(height < 1 || width < 1 || image_height % height != 0
                               || image_width % width != 0
                               || image_height / height != image_width / width,
                           StatusCode::InvalidDescription,
                           "YOLOX level {} is {} by {} cells; its stride does not divide the {} by "
                           "{} input equally along both",
                           level, height, width, image_height, image_width);
                SA_FAIL_IF(ports.classes[3] < 1, StatusCode::InvalidDescription,
                           "YOLOX level {} has a class port of {} channels; it needs at least 1",
                           level, ports.classes[3]);
                SA_FAIL_IF(ports.boxes[3] != static_cast<std::int64_t>(K_YOLOX_BOX_CHANNELS),
                           StatusCode::InvalidDescription,
                           "YOLOX level {} has a box port of {} channels; it needs {}", level,
                           ports.boxes[3], K_YOLOX_BOX_CHANNELS);
                SA_FAIL_IF(ports.objectness[3]
                               != static_cast<std::int64_t>(K_YOLOX_OBJECTNESS_CHANNELS),
                           StatusCode::InvalidDescription,
                           "YOLOX level {} has an objectness port of {} channels; it needs {}",
                           level, ports.objectness[3], K_YOLOX_OBJECTNESS_CHANNELS);
                SA_TRY(check_same_grid(ports.classes, ports.boxes, level, "box"));
                SA_TRY(check_same_grid(ports.classes, ports.objectness, level, "objectness"));

                return YoloxGrid{height, width, image_height / height};
            }
        } // namespace

        Result<YoloxLayout> derive_yolox_layout(
            std::int64_t image_height, std::int64_t image_width,
            SushiRuntime::span<const YoloxPortExtents> levels) noexcept
        {
            SA_FAIL_IF(image_height < 1 || image_width < 1, StatusCode::InvalidDescription,
                       "a YOLOX head needs an input of positive extents; got {} by {}",
                       image_height, image_width);
            SA_FAIL_IF(levels.empty(), StatusCode::InvalidDescription,
                       "a YOLOX head needs at least one level and was given none");

            YoloxLayout layout;
            layout.batch = levels[0].classes[0];
            layout.classes = levels[0].classes[3];
            SA_FAIL_IF(layout.batch < 1, StatusCode::InvalidDescription,
                       "YOLOX level 0 holds {} images; it needs at least 1", layout.batch);

            for (std::size_t level = 0; level < levels.size(); ++level)
            {
                SA_TRY_ASSIGN(const YoloxGrid grid,
                              derive_grid(levels[level], level, image_height, image_width));
                SA_FAIL_IF(levels[level].classes[0] != layout.batch
                               || levels[level].classes[3] != layout.classes,
                           StatusCode::InvalidDescription,
                           "YOLOX level {} holds {} images of {} classes; level 0 holds {} of {}",
                           level, levels[level].classes[0], levels[level].classes[3],
                           layout.batch, layout.classes);
                layout.levels.push_back(grid);
            }

            return Result<YoloxLayout>(std::move(layout));
        }

    } // namespace Vision::Detect::Yolox
} // namespace SushiAI
