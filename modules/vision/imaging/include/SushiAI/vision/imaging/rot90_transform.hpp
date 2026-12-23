/**************************************************************************/
/* rot90_transform.hpp                                                    */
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
 * @file rot90_transform.hpp
 * @brief Declares the random quarter turn of a sample.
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
    /**
     * @brief Turns a sample by 0, 1, 2 or 3 quarter turns counter-clockwise, drawn evenly.
     *
     * Pixels move without interpolation. An odd turn of a rectangle swaps its sides.
     */
    class Rot90Transform final : public SpatialTransform
    {
        public:
            /** @brief Builds the turn; OutOfMemory when it cannot be allocated. */
            [[nodiscard]] static Result<std::unique_ptr<Rot90Transform>> make() noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            /** @brief Takes boxes and masks, which it moves with the image. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            Rot90Transform() noexcept = default;

            /// @brief Holds the turned image before the swap.
            Image image_;

            /// @brief Holds the turned mask before the swap.
            Image mask_;
    };
} // namespace SushiAI::Vision::Imaging
