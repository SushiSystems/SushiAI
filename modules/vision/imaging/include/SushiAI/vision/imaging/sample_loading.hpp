/**************************************************************************/
/* sample_loading.hpp                                                     */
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
 * @file sample_loading.hpp
 * @brief Declares how a sample's image, labels and mask are loaded and fitted to a size.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <string_view>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>
#include <SushiAI/vision/imaging/mask_source.hpp>
#include <SushiAI/vision/imaging/sample_source.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds the scratch images a load reuses between calls. */
    struct LoadBuffers
    {
        /** @brief Receives a file's image at its stored resolution. */
        Image decoded;

        /** @brief Receives a resized one-channel image before it is expanded. */
        Image gray;
    };

    /** @brief Holds what one load leaves beside the resized image. */
    struct LoadedSample
    {
        /** @brief Holds the size of the decoded image before the resize. */
        ImageSize original_size{};

        /** @brief Holds the labels in the pixels of the resized image. */
        Labels labels;
    };

    /**
     * @brief Loads one image within a size, as RGB, with its labels converted to its pixels.
     * @param loaded Receives the resized image with K_RGB_CHANNELS.
     * @param owner Names the calling function at the start of a message.
     * @return The labels and the decoded size; the failure of the load or the resize;
     *         InvalidFile for a source that returned no pixels or a bad channel count.
     * @pre @p index is below source.size(); otherwise the process stops.
     */
    [[nodiscard]] Result<LoadedSample> load_resized_sample(const SampleSource& source,
                                                           std::size_t index, ImageSize size,
                                                           LoadBuffers& buffers, Image& loaded,
                                                           std::string_view owner) noexcept;

    /**
     * @brief Loads one mask and resizes it with nearest sampling as its image is resized.
     * @param decoded Receives the mask at its stored resolution.
     * @param mask Receives the resized one-channel mask.
     * @param owner Names the calling function at the start of a message.
     * @return The failure of the load; Incompatible for a mask of no pixels or of several
     *         channels; InvalidDescription for a size outside the bounds of an image.
     */
    [[nodiscard]] Status load_resized_mask(const MaskSource& source, std::size_t index,
                                           ImageSize size, Image& decoded, Image& mask,
                                           std::string_view owner) noexcept;
} // namespace SushiAI::Vision::Imaging
