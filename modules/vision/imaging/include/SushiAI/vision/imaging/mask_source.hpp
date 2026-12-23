/**************************************************************************/
/* mask_source.hpp                                                        */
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
 * @file mask_source.hpp
 * @brief Declares the seam the pipelines read the masks of their images through.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>

namespace SushiAI::Vision::Imaging
{
    /**
     * @brief Supplies, by index, the mask of each image a SampleSource supplies.
     *
     * A mask has one channel, one class index per pixel, and the size of its image.
     */
    class MaskSource
    {
        public:
            /** @brief Destroys the source through a base pointer. */
            virtual ~MaskSource() = default;

            /**
             * @brief Loads the mask of one image at the image's stored resolution.
             * @param index In [0, the image count of the SampleSource).
             * @return Success, or why the mask could not be read.
             */
            [[nodiscard]] virtual Status load(std::size_t index, Image& mask) const = 0;
    };
} // namespace SushiAI::Vision::Imaging
