/**************************************************************************/
/* policy_operations.hpp                                                  */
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
 * @file policy_operations.hpp
 * @brief Declares the single-parameter operations augmentation policies draw from.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>

namespace SushiAI::Vision::Imaging::Detail
{
    /** @brief Names one operation of a policy. */
    enum class PolicyOperation : std::uint8_t
    {
        Identity,     /**< Nothing. */
        ShearX,       /**< Columns move with the row by value per pixel. */
        ShearY,       /**< Rows move with the column by value per pixel. */
        TranslateX,   /**< Moves right by value pixels. */
        TranslateY,   /**< Moves down by value pixels. */
        Rotate,       /**< Turns about the centre by value degrees. */
        Brightness,   /**< Scales by 1 + value. */
        Color,        /**< Scales saturation by 1 + value; RGB only. */
        Contrast,     /**< Scales contrast by 1 + value. */
        Sharpness,    /**< Scales sharpness by 1 + value. */
        Posterize,    /**< Keeps value high bits. */
        Solarize,     /**< Inverts bytes at or above value. */
        AutoContrast, /**< Stretches each channel to the full range. */
        Equalize,     /**< Equalises each channel's histogram. */
    };

    /** @brief Holds the buffers an operation works in. */
    struct PolicyScratch
    {
        Image image; /**< The image before a warp or a filter. */
        Image mask;  /**< The mask before a warp. */
    };

    /** @brief Returns whether @p operation moves pixels, so labels and masks move too. */
    [[nodiscard]] bool is_geometric(PolicyOperation operation) noexcept;

    /**
     * @brief Applies @p operation at @p value to the canvas; labels and mask follow a warp.
     * @param fill Value of pixels a warp leaves uncovered; the mask takes its void value.
     */
    void apply_operation(PolicyOperation operation, float value, SampleCanvas& canvas,
                         std::uint8_t fill, PolicyScratch& scratch);
} // namespace SushiAI::Vision::Imaging::Detail
