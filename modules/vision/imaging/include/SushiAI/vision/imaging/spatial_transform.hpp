/**************************************************************************/
/* spatial_transform.hpp                                                  */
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
 * @file spatial_transform.hpp
 * @brief Declares a transform that moves pixels, boxes, polygons and the mask together.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/random.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>

namespace SushiAI::Vision::Imaging
{
    /**
     * @brief Changes the geometry of a sample, keeping image, labels and mask aligned.
     *
     * An implementer may keep scratch images, so one instance serves one thread.
     */
    class SpatialTransform
    {
        public:
            /** @brief Destroys the transform through a base pointer. */
            virtual ~SpatialTransform() = default;

            /**
             * @brief Transforms a sample with the draws of one generator.
             * @return Success, or why the sample could not be transformed.
             */
            [[nodiscard]] virtual Status apply(SampleCanvas& canvas, Random& random) noexcept = 0;

            /**
             * @brief Checks that the stage takes samples that carry @p content.
             * @return Success; else why its apply() refuses such a sample.
             */
            [[nodiscard]] virtual Status check_content(
                const SampleContent& content) const noexcept = 0;
    };
} // namespace SushiAI::Vision::Imaging
