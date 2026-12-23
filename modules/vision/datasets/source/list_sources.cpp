/**************************************************************************/
/* list_sources.cpp                                                       */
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
 * @file list_sources.cpp
 * @brief Implements the loads of a sample list's images and masks.
 * @author Mustafa Garip
 */

#include "list_sources.hpp"

#include <SushiAI/vision/codecs/decode_options.hpp>
#include <SushiAI/vision/datasets/load_sample_image.hpp>
#include <SushiAI/vision/datasets/load_sample_mask.hpp>

namespace SushiAI::Vision::Datasets::Detail
{
    std::size_t ListImages::size() const noexcept
    {
        return list_->samples.size();
    }

    Status ListImages::load(std::size_t index, Imaging::Image& image,
                            Imaging::FileLabels& labels) const
    {
        Codecs::DecodeOptions decoding;
        decoding.layout = Codecs::ChannelLayout::Color;

        SA_TRY(load_sample_image(*list_, index, decoding, image, *source_));
        labels = list_->samples[index].objects;
        return Status();
    }

    Status ListMasks::load(std::size_t index, Imaging::Image& mask) const
    {
        return load_sample_mask(*list_, index, mask, *source_);
    }
} // namespace SushiAI::Vision::Datasets::Detail
