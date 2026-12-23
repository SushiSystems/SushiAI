/**************************************************************************/
/* tta_config.hpp                                                         */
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
 * @file tta_config.hpp
 * @brief Declares the views test-time augmentation runs and the size of each.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>

namespace SushiAI
{
    namespace Vision::Inference
    {
        /** @brief States the views of one image: each scale plain and, if set, mirrored. */
        struct TTAConfig
        {
            std::vector<float> scales = {1.0f}; /**< A view's input side over the model's. */
            bool horizontal_flip = true;        /**< Also runs each scale mirrored. */
            std::int32_t stride = 32;           /**< A scaled side is a multiple of it. */
        };

        /** @brief Returns how many views of one image @p config runs. */
        [[nodiscard]] std::size_t count_views(const TTAConfig& config) noexcept;

        /**
         * @brief Refuses a config that runs no usable view.
         * @return InvalidDescription for no scale, a scale that is not finite and above 0, or a
         *         stride below 1.
         */
        [[nodiscard]] Status check_tta_config(const TTAConfig& config) noexcept;

        /**
         * @brief Returns the input size of the view of @p base at @p scale.
         * @pre check_tta_config() passes on the config the scale and the stride come from.
         * @return @p base at scale 1; else each side scaled and rounded to a multiple of the
         *         stride, one stride at least.
         */
        [[nodiscard]] Imaging::ImageSize scaled_view_size(Imaging::ImageSize base, float scale,
                                                          std::int32_t stride) noexcept;

    } // namespace Vision::Inference
} // namespace SushiAI
