/**************************************************************************/
/* box_merger.hpp                                                         */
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
 * @file box_merger.hpp
 * @brief Declares the interface that merges the detections of several views of one image.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#pragma once

#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Vision::Detect
    {
        /** @brief Merges the `[n, 6]` detections of several views of one image into one list. */
        class BoxMerger
        {
            public:
                /** @brief Releases the merger. */
                virtual ~BoxMerger() = default;

                /**
                 * @brief Writes the rows merged from @p views, highest score first.
                 * @param views One `[n, 6]` array per view, all in the same coordinates.
                 * @param merged Receives `[m, 6]`; replaced.
                 * @return InvalidDescription for a length that is no multiple of 6, or for a
                 *         setting the merger cannot use.
                 */
                [[nodiscard]] virtual Status merge(
                    SushiRuntime::span<const std::vector<float>> views,
                    std::vector<float>& merged) const noexcept = 0;
        };

    } // namespace Vision::Detect
} // namespace SushiAI
