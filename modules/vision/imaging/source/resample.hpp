/**************************************************************************/
/* resample.hpp                                                           */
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
 * @file resample.hpp
 * @brief Declares the bicubic and area resize kernels the random crop chooses between.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/vision/imaging/image.hpp>

namespace SushiAI::Vision::Imaging::Detail
{
    /**
     * @brief Resizes with the Keys bicubic kernel (a = -0.5), pixel centres aligned.
     * @param destination Reset to @p size and the source's channels; not the source.
     */
    void resize_bicubic(ImageView source, ImageSize size, Image& destination);

    /**
     * @brief Resizes by averaging the source area each destination pixel covers.
     * @param destination Reset to @p size and the source's channels; not the source.
     */
    void resize_area(ImageView source, ImageSize size, Image& destination);
} // namespace SushiAI::Vision::Imaging::Detail
