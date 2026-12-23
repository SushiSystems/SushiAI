/**************************************************************************/
/* tone_tables.hpp                                                        */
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
 * @file tone_tables.hpp
 * @brief Declares the builders of the tone curves' byte tables.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>

#include <SushiAI/vision/imaging/image.hpp>

#include "adjustments.hpp"

namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Returns 255 (v / 255)^gamma. */
    [[nodiscard]] ByteTable gamma_table(float gamma) noexcept;

    /** @brief Returns the table that keeps the @p bits high bits, 1 to 8. */
    [[nodiscard]] ByteTable posterize_table(std::int32_t bits) noexcept;

    /** @brief Returns the table that inverts every byte at or above @p threshold. */
    [[nodiscard]] ByteTable solarize_table(std::int32_t threshold) noexcept;

    /** @brief Fills one table per channel that stretches its range to [0, 255]. */
    void auto_contrast_tables(ImageView image,
                              std::array<ByteTable, K_MAX_CHANNELS>& tables) noexcept;

    /** @brief Fills one table per channel with PIL's equalisation of its histogram. */
    void equalize_tables(ImageView image,
                         std::array<ByteTable, K_MAX_CHANNELS>& tables) noexcept;
} // namespace SushiAI::Vision::Imaging::Detail
