/**************************************************************************/
/* adjustments.hpp                                                        */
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
 * @file adjustments.hpp
 * @brief Declares the colour and sharpness adjustments the photometric transforms share.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>

#include <SushiAI/vision/imaging/image.hpp>

namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Maps one byte to another. */
    using ByteTable = std::array<std::uint8_t, 256>;

    /** @brief Returns a value rounded and clamped to a byte. */
    [[nodiscard]] std::uint8_t clamp_byte(float value) noexcept;

    /** @brief Returns the BT.601 luminance of an RGB pixel. */
    [[nodiscard]] std::uint8_t luminance(const std::uint8_t* rgb) noexcept;

    /** @brief Passes channel c of every pixel through tables[c]. */
    void apply_tables(Image& image, const std::array<ByteTable, K_MAX_CHANNELS>& tables) noexcept;

    /** @brief Multiplies every byte by @p factor. */
    void adjust_brightness(Image& image, float factor) noexcept;

    /** @brief Blends every byte with the image's mean luminance: mean + factor (v - mean). */
    void adjust_contrast(Image& image, float factor) noexcept;

    /** @brief Blends every RGB pixel with its luminance: gray + factor (v - gray). */
    void adjust_saturation(Image& image, float factor) noexcept;

    /** @brief Turns the hue of every RGB pixel by @p turns of a full circle. */
    void shift_hue(Image& image, float turns) noexcept;

    /** @brief Replaces every channel of an RGB pixel with its luminance. */
    void to_gray_rgb(Image& image) noexcept;

    /**
     * @brief Blends an image with its 3x3 smoothing: smooth + factor (v - smooth).
     *
     * PIL's Sharpness: the kernel is 1 around 5 over 13, and the border pixels stay.
     * @param destination Reset to the source's size; not the source.
     */
    void sharpen(ImageView source, float factor, Image& destination);
} // namespace SushiAI::Vision::Imaging::Detail
