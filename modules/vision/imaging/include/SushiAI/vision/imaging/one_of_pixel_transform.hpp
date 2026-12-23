/**************************************************************************/
/* one_of_pixel_transform.hpp                                             */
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
 * @file one_of_pixel_transform.hpp
 * @brief Declares the draw of one pixel transform among several.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/pixel_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Applies one of its transforms, each drawn with equal chance. */
    class OneOfPixelTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the choice.
             * @return It, or InvalidDescription for no transform or a null one.
             */
            [[nodiscard]] static Result<std::unique_ptr<OneOfPixelTransform>> make(
                std::vector<std::unique_ptr<PixelTransform>> choices) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores the choices make() has checked. */
            explicit OneOfPixelTransform(
                std::vector<std::unique_ptr<PixelTransform>> choices) noexcept
                : choices_(std::move(choices))
            {

            }

            /// @brief Holds the transforms drawn from.
            std::vector<std::unique_ptr<PixelTransform>> choices_;
    };
} // namespace SushiAI::Vision::Imaging
