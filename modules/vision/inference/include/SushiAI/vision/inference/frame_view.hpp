/**************************************************************************/
/* frame_view.hpp                                                         */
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
 * @file frame_view.hpp
 * @brief Declares PixelFormat and FrameView for strided 8-bit image frames.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiAI/vision/imaging/image.hpp>

namespace SushiAI::Vision::Inference
{
    /** @brief Names the channel order of an 8-bit three-channel input frame. */
    enum class PixelFormat : std::uint8_t
    {
        Rgb8 = 0, /**< Red, green, blue bytes per pixel. */
        Bgr8 = 1, /**< Blue, green, red bytes per pixel. */
    };

    /**
     * @brief Refers to an 8-bit HWC image buffer with an arbitrary row stride.
     *
     * When row_stride_bytes is 0, rows are tightly packed at width * channels bytes.
     */
    struct FrameView
    {
        const std::uint8_t* data = nullptr;    /**< First byte of row 0; not owned. */
        std::int32_t width = 0;                /**< Columns in pixels. */
        std::int32_t height = 0;               /**< Rows in pixels. */
        std::int32_t channels = 3;             /**< Channels per pixel (1 to 4). */
        std::size_t row_stride_bytes = 0;      /**< Bytes between row starts; 0 means packed. */
        PixelFormat format = PixelFormat::Rgb8; /**< Channel order for 3-channel frames. */

        /** @brief Returns the frame dimensions as an ImageSize (height first). */
        [[nodiscard]] constexpr Imaging::ImageSize size() const noexcept
        {
            return Imaging::ImageSize{height, width};
        }

        /** @brief Returns the byte count of one tightly packed pixel row. */
        [[nodiscard]] constexpr std::size_t packed_row_bytes() const noexcept
        {
            return static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
        }

        /** @brief Returns row_stride_bytes when non-zero, otherwise packed_row_bytes(). */
        [[nodiscard]] constexpr std::size_t effective_stride() const noexcept
        {
            return row_stride_bytes != 0 ? row_stride_bytes : packed_row_bytes();
        }
    };

} // namespace SushiAI::Vision::Inference
