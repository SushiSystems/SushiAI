/**************************************************************************/
/* sample_loading.cpp                                                     */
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
 * @file sample_loading.cpp
 * @brief Implements the load of a sample's image, labels and mask fitted within a size.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/sample_loading.hpp>

#include <utility>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/gray.hpp>
#include <SushiAI/vision/imaging/resize.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Holds the channel count of a mask. */
        constexpr std::int32_t K_MASK_CHANNELS = 1;
    } // namespace

    Result<LoadedSample> load_resized_sample(const SampleSource& source, std::size_t index,
                                             ImageSize size, LoadBuffers& buffers, Image& loaded,
                                             std::string_view owner) noexcept
    {
        SA_FATAL_IF(index >= source.size(), "{}: sample index {} is outside a source of {} images",
                    owner, index, source.size());

        FileLabels file_labels;
        SA_TRY(source.load(index, buffers.decoded, file_labels));

        const std::int32_t channels = buffers.decoded.channels();
        SA_FAIL_IF(!is_valid_size(buffers.decoded.size()), StatusCode::InvalidFile,
                   "{}: the source returned no pixels for image {}", owner, index);
        SA_FAIL_IF(channels != K_GRAY_CHANNELS && channels != K_RGB_CHANNELS,
                   StatusCode::InvalidFile,
                   "{}: the source returned {} channels for image {}; a detection image "
                   "has {} or {}",
                   owner, channels, index, K_GRAY_CHANNELS, K_RGB_CHANNELS);

        if (channels == K_GRAY_CHANNELS)
        {
            SA_TRY(resize_within(buffers.decoded.view(), size, buffers.gray));
            SA_TRY(expand_gray(buffers.gray.view(), loaded));
        }
        else
        {
            SA_TRY(resize_within(buffers.decoded.view(), size, loaded));
        }

        LoadedSample result;
        result.original_size = buffers.decoded.size();
        result.labels = to_pixel_labels(resample_polygons(std::move(file_labels)), loaded.size());
        return Result<LoadedSample>(std::move(result));
    }

    Status load_resized_mask(const MaskSource& source, std::size_t index, ImageSize size,
                             Image& decoded, Image& mask, std::string_view owner) noexcept
    {
        SA_TRY(source.load(index, decoded));
        SA_FAIL_IF(!is_valid_size(decoded.size()) || decoded.channels() != K_MASK_CHANNELS,
                   StatusCode::Incompatible,
                   "{}: the mask of image {} is {}x{} of {} channels; a mask holds one class "
                   "index per pixel",
                   owner, index, decoded.height(), decoded.width(), decoded.channels());
        SA_FAIL_IF(!is_valid_size(size), StatusCode::InvalidDescription,
                   "{}: an image_size of {}x{} has a side outside [1, {}]", owner, size.height,
                   size.width, K_MAX_IMAGE_SIDE);

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            resize_nearest(decoded.view(), fit_within(decoded.size(), size), mask);
            return Status();
        });
    }
} // namespace SushiAI::Vision::Imaging
