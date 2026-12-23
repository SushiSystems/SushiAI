/**************************************************************************/
/* vertical_flip_transform.hpp                                            */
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
 * @file vertical_flip_transform.hpp
 * @brief Declares the random vertical flip as a spatial transform of a chain.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/spatial_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Mirrors a sample top to bottom with a probability: y becomes height - y. */
    class VerticalFlipTransform final : public SpatialTransform
    {
        public:
            /**
             * @brief Builds the flip.
             * @return The transform; InvalidDescription for a probability outside [0, 1].
             */
            [[nodiscard]] static Result<std::unique_ptr<VerticalFlipTransform>> make(
                float probability) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            /** @brief Takes boxes and masks, which it moves with the image. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores a probability that make() has checked. */
            explicit VerticalFlipTransform(float probability) noexcept : probability_(probability)
            {

            }

            /// @brief Holds the probability of a flip.
            float probability_;

            /// @brief Holds the mirrored image before the swap.
            Image image_;

            /// @brief Holds the mirrored mask before the swap.
            Image mask_;
    };
} // namespace SushiAI::Vision::Imaging
