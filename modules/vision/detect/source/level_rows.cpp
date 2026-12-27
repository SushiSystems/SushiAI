/**************************************************************************/
/* level_rows.cpp                                                         */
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
 * @file level_rows.cpp
 * @brief Implements the copies between one level's rows and an array over every anchor.
 * @author Mustafa Garip
 * @see modules/vision/detect/include/SushiAI/vision/detect/level_rows.md
 */

#include <SushiAI/vision/detect/level_rows.hpp>

#include <algorithm>
#include <cstddef>

#include <SushiAI/failure/check.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        namespace
        {
            /** @brief Returns InvalidDescription unless the level lies inside its anchors. */
            [[nodiscard]] Status check_placement(const LevelPlacement& placement) noexcept
            {
                SA_FAIL_IF(placement.batch < 0 || placement.channels < 0 || placement.anchors < 0,
                           StatusCode::InvalidDescription,
                           "a joined array has no negative extent; got [{}, {}, {}]",
                           placement.batch, placement.anchors, placement.channels);
                SA_FAIL_IF(placement.anchor_offset < 0 || placement.level_anchors < 0
                               || placement.level_anchors
                                      > placement.anchors - placement.anchor_offset,
                           StatusCode::InvalidDescription,
                           "a level of {} anchors at offset {} does not fit in {} anchors",
                           placement.level_anchors, placement.anchor_offset, placement.anchors);
                return Status();
            }

            /** @brief Returns InvalidDescription unless both arrays hold what @p placement says. */
            [[nodiscard]] Status check_arrays(const LevelPlacement& placement, std::size_t level,
                                              std::size_t joined) noexcept
            {
                SA_TRY(check_placement(placement));

                const std::int64_t per_anchor = placement.batch * placement.channels;
                const std::int64_t level_values = per_anchor * placement.level_anchors;
                const std::int64_t joined_values = per_anchor * placement.anchors;
                SA_FAIL_IF(static_cast<std::int64_t>(level) != level_values
                               || static_cast<std::int64_t>(joined) != joined_values,
                           StatusCode::InvalidDescription,
                           "the placement needs {} level values and {} joined values; got {} "
                           "and {}",
                           level_values, joined_values, level, joined);
                return Status();
            }

            /**
             * @brief Calls @p copy once per image with the first value of its rows in the level
             *        array, the first in the joined array, and how many values they are.
             */
            template<typename Copy>
            void for_each_image(const LevelPlacement& placement, const Copy& copy) noexcept
            {
                const std::int64_t run = placement.level_anchors * placement.channels;
                const std::int64_t stride = placement.anchors * placement.channels;
                const std::int64_t offset = placement.anchor_offset * placement.channels;
                for (std::int64_t image = 0; image < placement.batch; ++image)
                    copy(image * run, image * stride + offset, run);
            }
        } // namespace

        Status join_level(SushiRuntime::span<const float> level, const LevelPlacement& placement,
                          SushiRuntime::span<float> joined) noexcept
        {
            SA_TRY(check_arrays(placement, level.size(), joined.size()));

            for_each_image(placement,
                           [&](std::int64_t from, std::int64_t into, std::int64_t count)
            {
                std::copy_n(level.data() + from, count, joined.data() + into);
            });
            return Status();
        }

        Status split_level(SushiRuntime::span<const float> joined, const LevelPlacement& placement,
                           SushiRuntime::span<float> level) noexcept
        {
            SA_TRY(check_arrays(placement, level.size(), joined.size()));

            for_each_image(placement,
                           [&](std::int64_t into, std::int64_t from, std::int64_t count)
            {
                std::copy_n(joined.data() + from, count, level.data() + into);
            });
            return Status();
        }

    } // namespace Vision::Detect
} // namespace SushiAI
