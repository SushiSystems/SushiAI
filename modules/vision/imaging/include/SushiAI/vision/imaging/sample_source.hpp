/**************************************************************************/
/* sample_source.hpp                                                      */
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
 * @file sample_source.hpp
 * @brief Declares the seam the pipelines read decoded images and their labels through.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>

namespace SushiAI::Vision::Imaging
{
    /**
     * @brief Supplies decoded images and their file labels by index.
     *
     * The pipelines read a dataset through this seam, so a test supplies images from
     * memory and a run supplies them from raw image files.
     */
    class SampleSource
    {
        public:
            /** @brief Destroys the source through a base pointer. */
            virtual ~SampleSource() = default;

            /** @brief Returns the number of images, above zero. */
            [[nodiscard]] virtual std::size_t size() const noexcept = 0;

            /**
             * @brief Loads one decoded image at its stored resolution with its labels.
             *
             * The image has one channel or K_RGB_CHANNELS; a pipeline expands the first. Callable
             * from several threads at once when one source feeds several pipelines.
             * @param index In [0, size()).
             * @return Success, or the failure that kept the image from being read.
             */
            [[nodiscard]] virtual Status load(std::size_t index, Image& image,
                                              FileLabels& labels) const = 0;
    };
} // namespace SushiAI::Vision::Imaging
