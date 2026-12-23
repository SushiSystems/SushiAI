/**************************************************************************/
/* sample_canvas.hpp                                                      */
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
 * @file sample_canvas.hpp
 * @brief Declares the sample a transform chain works on: image, labels and aligned mask.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Tells what some sample of a run carries beside its pixels. */
    struct SampleContent
    {
        bool boxes = false; /**< Some sample holds objects. */
        bool masks = false; /**< Some sample is drawn with its mask. */
    };

    /** @brief Holds the mutable image, labels and optional mask of one sample in flight. */
    struct SampleCanvas
    {
        /** @brief Holds the RGB image the next transform reads. */
        Image image;

        /** @brief Holds the classes, boxes and polygons in the pixels of image. */
        Labels labels;

        /** @brief Points at the one-channel mask of image's size; null without a mask. */
        Image* mask = nullptr;

        /** @brief Holds the class index written where no mask pixel lands. */
        std::uint8_t mask_void_value = 255;

        /** @brief Holds the size of the decoded image of the sample. */
        ImageSize original_size{};

        /** @brief Holds that image's size after it was fitted within the training size. */
        ImageSize loaded_size{};

        /// @brief Holds which of an epoch's reads of the sample this is, from 0.
        std::uint32_t copy = 0;
    };
} // namespace SushiAI::Vision::Imaging
