/**************************************************************************/
/* crop.hpp                                                               */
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
 * @file crop.hpp
 * @brief Declares the crop of a sample to a rectangle of its pixels.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>

namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Holds a rectangle of whole pixels inside an image. */
    struct PixelRect
    {
        std::int32_t left = 0;   /**< First column. */
        std::int32_t top = 0;    /**< First row. */
        std::int32_t width = 0;  /**< Columns, at least 1. */
        std::int32_t height = 0; /**< Rows, at least 1. */
    };

    /** @brief Copies the pixels of a rectangle into @p destination. */
    void crop_pixels(ImageView source, const PixelRect& rect, Image& destination) noexcept;

    /**
     * @brief Replaces the canvas with one rectangle of it: pixels, mask and labels.
     *
     * Labels move by the rectangle's origin, are clipped to it and filtered as OutputFrame states.
     * @param image_scratch Holds the cropped image before the swap.
     * @param mask_scratch Holds the cropped mask before the swap.
     */
    void crop_canvas(SampleCanvas& canvas, const PixelRect& rect, Image& image_scratch,
                     Image& mask_scratch);
} // namespace SushiAI::Vision::Imaging::Detail
