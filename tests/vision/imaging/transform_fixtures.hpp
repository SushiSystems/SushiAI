/**************************************************************************/
/* transform_fixtures.hpp                                                 */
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
 * @file transform_fixtures.hpp
 * @brief Declares the canvases and counts the transform tests share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>

namespace SushiAI::Test
{
    /** @brief Returns a three-channel image whose byte at offset i is i modulo 251. */
    inline Vision::Imaging::Image counted_image(Vision::Imaging::ImageSize size)
    {
        Vision::Imaging::Image image(size, 3);
        for (std::size_t i = 0; i < image.byte_count(); ++i)
            image.data()[i] = static_cast<std::uint8_t>(i % 251);
        return image;
    }

    /** @brief Returns a copy of @p image that owns its bytes. */
    inline Vision::Imaging::Image copy_of(const Vision::Imaging::Image& image)
    {
        Vision::Imaging::Image copy(image.size(), image.channels());
        std::memcpy(copy.data(), image.data(), image.byte_count());
        return copy;
    }

    /** @brief Returns a canvas of counted_image() with one box of class 1 at [1, 1, 5, 4]. */
    inline Vision::Imaging::SampleCanvas boxed_canvas(Vision::Imaging::ImageSize size)
    {
        Vision::Imaging::SampleCanvas canvas;
        canvas.image = counted_image(size);
        canvas.labels.add(1, Vision::Imaging::PixelBox{1.0f, 1.0f, 5.0f, 4.0f});
        canvas.original_size = size;
        canvas.loaded_size = size;
        return canvas;
    }

    /** @brief Returns how many bytes of @p image equal @p value. */
    inline std::size_t count_bytes(const Vision::Imaging::Image& image, std::uint8_t value)
    {
        std::size_t count = 0;
        for (std::size_t i = 0; i < image.byte_count(); ++i)
            count += image.data()[i] == value ? 1 : 0;
        return count;
    }

    /** @brief Returns whether every box of @p canvas lies inside its image. */
    inline bool boxes_inside(const Vision::Imaging::SampleCanvas& canvas)
    {
        for (const Vision::Imaging::PixelBox& box : canvas.labels.boxes())
        {
            if (box.x1 < 0.0f || box.y1 < 0.0f ||
                box.x2 > static_cast<float>(canvas.image.width()) ||
                box.y2 > static_cast<float>(canvas.image.height()))
                return false;
        }
        return true;
    }
} // namespace SushiAI::Test
