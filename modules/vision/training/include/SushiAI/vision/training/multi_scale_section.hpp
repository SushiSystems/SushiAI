/**************************************************************************/
/* multi_scale_section.hpp                                                */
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
 * @file multi_scale_section.hpp
 * @brief Declares the "multi_scale" section and the size each batch of a run is trained at.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Holds the name the refusals of the section state. */
    inline constexpr std::string_view K_MULTI_SCALE_SECTION = "multi_scale";

    /** @brief Holds one input size a batch may be trained at. */
    struct TrainingSize
    {
        std::int64_t height = 0; /**< Rows of the input. */
        std::int64_t width = 0;  /**< Columns of the input. */
    };

    /** @brief Holds what a "multi_scale" section states. */
    struct MultiScaleSchedule
    {
        std::vector<TrainingSize> sizes; /**< The sizes drawn from, each once. */
        std::int64_t every = 10;         /**< The batches trained at one drawn size. */
    };

    /**
     * @brief Reads the "multi_scale" section of a training file.
     * @return Nothing for a null section; the schedule; or InvalidDescription for a key or a
     *         value the section does not take, no size, a repeated size or an "every" under 1.
     */
    [[nodiscard]] Result<std::optional<MultiScaleSchedule>> read_multi_scale_section(
        const Config::Value& section) noexcept;

    /**
     * @brief Returns the index into the sizes of @p schedule of batch @p batch of a run of
     *        seed @p seed; the draw changes every "every" batches.
     * @pre @p schedule holds a size and an "every" of at least 1.
     */
    [[nodiscard]] std::size_t draw_size_index(const MultiScaleSchedule& schedule,
                                              std::uint64_t seed, std::uint64_t batch) noexcept;

    /**
     * @brief Returns how many of the first @p batches batches were trained at each size of
     *        @p schedule, which a resumed run restores its steps with.
     * @return One count per size, or the allocation's failure.
     */
    [[nodiscard]] Result<std::vector<std::uint64_t>> count_batches_per_size(
        const MultiScaleSchedule& schedule, std::uint64_t seed, std::uint64_t batches) noexcept;
} // namespace SushiAI::Vision::Training
