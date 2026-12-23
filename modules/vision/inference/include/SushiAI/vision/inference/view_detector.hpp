/**************************************************************************/
/* view_detector.hpp                                                      */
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
 * @file view_detector.hpp
 * @brief Declares the interface that detects in the views of one input size.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#pragma once

#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>

namespace SushiAI
{
    namespace Vision::Inference
    {
        /** @brief Detects in a batch of images of one input size. */
        class ViewDetector
        {
            public:
                /** @brief Releases the detector. */
                virtual ~ViewDetector() = default;

                /** @brief Returns the rows and columns of the images detect() reads. */
                [[nodiscard]] virtual Imaging::ImageSize input_size() const noexcept = 0;

                /**
                 * @brief Writes one `[n, 6]` row list per image, in pixels of input_size().
                 * @param images [batch, height, width, channels] at input_size().
                 */
                [[nodiscard]] virtual Status detect(
                    SushiRuntime::span<const float> images,
                    std::vector<std::vector<float>>& rows) noexcept = 0;
        };

    } // namespace Vision::Inference
} // namespace SushiAI
