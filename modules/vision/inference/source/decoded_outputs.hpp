/**************************************************************************/
/* decoded_outputs.hpp                                                    */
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
 * @file decoded_outputs.hpp
 * @brief Declares the names an output stage publishes decoded detections under.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace SushiAI::Vision::Inference::Detail
{
    /** @brief Names the source of the parts of a pyramid level. */
    inline constexpr std::string_view K_DECODED_LEVEL = "level";

    /** @brief Names `[R, 4]` boxes: centre x, centre y, width and height in input pixels. */
    inline constexpr std::string_view K_DECODED_BOXES = "boxes";

    /** @brief Names the `[R]` largest score of each row. */
    inline constexpr std::string_view K_DECODED_BEST = "best";

    /** @brief Names the INT64 `[R]` class of each row's largest score. */
    inline constexpr std::string_view K_DECODED_LABEL = "label";

    /** @brief Names the scores of every class: `[R, C]`, or `[B, K, C]` of the chosen rows. */
    inline constexpr std::string_view K_DECODED_SCORES = "scores";

    /** @brief Names the INT64 `[B, K]` rows chosen among all anchors of the batch. */
    inline constexpr std::string_view K_DECODED_ROWS = "rows";

    /** @brief Returns "<source>.<index>.<part>", the name of a part of one level or slot. */
    [[nodiscard]] std::string decoded_name(std::string_view source, std::size_t index,
                                           std::string_view part);

} // namespace SushiAI::Vision::Inference::Detail
